"""In-process token-level LLM predictor using llama_cpp on CPU."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Self

from dotenv import load_dotenv
from llama_cpp import Llama
import numpy as np

from lac.constants import (
    DEFAULT_N_CTX,
    DEFAULT_N_GPU_LAYERS,
    DEFAULT_THREADS,
    SCALE,
)

DEFAULT_BOS_TOKEN_ID: int = 151643


class TokenPredictor:
    """Deterministic CPU-only token probability predictor backed by llama_cpp."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        n_ctx: int = DEFAULT_N_CTX,
        n_threads: int | None = None,
        llm: Llama | None = None,
    ) -> None:
        """Initialize the llama_cpp model for bit-exact CPU inference.

        Loads ``MODEL_PATH`` and ``THREADS`` from ``.env`` via ``python-dotenv``
        when explicit arguments are not supplied. Forces ``n_gpu_layers=0`` so
        encoder and decoder runs produce identical logits.

        Args:
            model_path: Path to the GGUF model file (overrides ``MODEL_PATH``).
            n_ctx: Context window size in tokens (default ``2048``).
            n_threads: CPU thread count (overrides ``THREADS``, default ``8``).
            llm: Optional pre-constructed ``Llama`` instance (for unit testing).

        Raises:
            ValueError: If ``model_path`` is omitted and ``MODEL_PATH`` is unset.
            FileNotFoundError: If the resolved model file does not exist.
        """
        load_dotenv()

        if llm is not None:
            self._model_path = Path(model_path) if model_path is not None else Path("mock.gguf")
            self._n_threads = (
                n_threads
                if n_threads is not None
                else int(os.getenv("THREADS", str(DEFAULT_THREADS)))
            )
            self._llm = llm
        else:
            raw_path = (
                str(model_path)
                if model_path is not None
                else os.getenv("MODEL_PATH", "")
            )
            if not raw_path:
                raise ValueError(
                    "MODEL_PATH is not set. Set MODEL_PATH in .env or pass --model-path."
                )
            resolved_path = Path(raw_path)
            if not resolved_path.is_file():
                raise FileNotFoundError(f"GGUF model file not found: {resolved_path}")

            self._model_path = resolved_path
            self._n_threads = (
                n_threads
                if n_threads is not None
                else int(os.getenv("THREADS", str(DEFAULT_THREADS)))
            )
            self._llm = Llama(
                model_path=str(self._model_path),
                n_ctx=n_ctx,
                n_threads=self._n_threads,
                n_gpu_layers=DEFAULT_N_GPU_LAYERS,
                logits_all=True,
                seed=0,
                verbose=False,
            )

        bos_meta = self._llm.metadata.get("tokenizer.ggml.bos_token_id")
        if bos_meta is not None:
            self._bos_token = int(bos_meta)
        else:
            bos_id = self._llm.token_bos()
            self._bos_token = bos_id if bos_id >= 0 else DEFAULT_BOS_TOKEN_ID

        self._vocab_size: int = int(self._llm.n_vocab())

    @property
    def model_path(self) -> Path:
        """Return the resolved GGUF model path."""
        return self._model_path

    @property
    def model_name(self) -> str:
        """Return the GGUF filename stored in .lac headers."""
        return self._model_path.name

    @property
    def vocab_size(self) -> int:
        """Return the model vocabulary size."""
        return self._vocab_size

    @property
    def bos_token(self) -> int:
        """Return the BOS token ID evaluated on reset."""
        return self._bos_token

    @property
    def n_threads(self) -> int:
        """Return the configured CPU thread count."""
        return self._n_threads

    @property
    def n_gpu_layers(self) -> int:
        """Return the configured GPU layer offload count (always 0 for CPU)."""
        return int(self._llm.model_params.n_gpu_layers)

    def reset(self) -> None:
        """Reset KV cache state and evaluate the model's BOS token."""
        self._llm.reset()
        self._llm.eval([self._bos_token])

    def advance(self, token_id: int) -> None:
        """Advance model state by evaluating a single token ID.

        Args:
            token_id: Next token ID in ``[0, vocab_size)``.
        """
        self._llm.eval([token_id])

    def probs_cdf(self) -> list[int]:
        """Compute the integer CDF of length ``vocab_size + 1`` summing to ``SCALE``.

        Takes logits from the last evaluated token position, computes a
        float64 softmax after subtracting the maximum logit, allocates
        ``1 + floor(p * (SCALE - V))`` per token, and distributes any remaining
        deficit by largest remainder with ascending token index tie-breaking.

        Returns:
            Cumulative frequency list of length ``vocab_size + 1`` with
            ``cdf[0] == 0`` and ``cdf[-1] == SCALE``.

        Raises:
            RuntimeError: If called before ``reset()`` or if ``SCALE < vocab_size``.
        """
        if self._llm.n_tokens <= 0:
            raise RuntimeError("TokenPredictor.reset() must be called before probs_cdf().")

        logits = np.asarray(
            self._llm.scores[self._llm.n_tokens - 1],
            dtype=np.float64,
        )
        vocab_size = int(logits.shape[0])
        if SCALE < vocab_size:
            raise RuntimeError(
                f"SCALE ({SCALE}) must be >= vocab_size ({vocab_size})."
            )

        shifted = logits - np.max(logits)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)

        available = SCALE - vocab_size
        exact = probs * available
        floored = np.floor(exact).astype(np.int64)
        counts = 1 + floored
        remainders = exact - floored

        deficit = int(SCALE - np.sum(counts))
        if deficit > 0:
            order = np.argsort(-remainders, kind="mergesort")
            counts[order[:deficit]] += 1
        elif deficit < 0:
            order = np.argsort(remainders, kind="mergesort")
            remaining = -deficit
            for idx in order:
                if counts[idx] > 1:
                    counts[idx] -= 1
                    remaining -= 1
                    if remaining == 0:
                        break

        cdf = np.empty(vocab_size + 1, dtype=np.int64)
        cdf[0] = 0
        np.cumsum(counts, out=cdf[1:])
        return cdf.tolist()

    def tokenize(self, data: bytes) -> list[int]:
        """Tokenize raw UTF-8 bytes without prepending BOS.

        Args:
            data: Input UTF-8 byte sequence.

        Returns:
            List of integer token IDs.
        """
        return self._llm.tokenize(data, add_bos=False)

    def detokenize(self, tokens: list[int]) -> bytes:
        """Detokenize a sequence of token IDs back into raw bytes.

        Args:
            tokens: List of token IDs produced by ``tokenize()``.

        Returns:
            Decoded byte sequence.
        """
        return self._llm.detokenize(tokens)

    def close(self) -> None:
        """Release underlying llama_cpp model resources."""
        close_fn = getattr(self._llm, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> Self:
        """Enter the context manager and return this predictor."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the context manager and release resources."""
        self.close()
