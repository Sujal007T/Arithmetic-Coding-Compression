"""Tests for model-name mismatch detection during decoding."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rich.console import Console

from lac.decode import decode_file, parse_header
from lac.encode import encode_text
from lac.predictor import TokenPredictor


class _StubLlama:
    """Minimal deterministic Llama stub for model-mismatch testing."""

    def __init__(self, vocab_size: int = 256) -> None:
        self._vocab = vocab_size
        self.scores = np.zeros((32, vocab_size), dtype=np.float32)
        self.n_tokens = 0
        self.metadata = {"tokenizer.ggml.bos_token_id": "0"}
        self.model_params = SimpleNamespace(n_gpu_layers=0)

    def n_vocab(self) -> int:
        return self._vocab

    def token_bos(self) -> int:
        return 0

    def reset(self) -> None:
        self.n_tokens = 0

    def eval(self, tokens: list[int]) -> None:
        for tok in tokens:
            row = np.zeros(self._vocab, dtype=np.float32)
            row[tok % self._vocab] = 2.0
            self.scores[self.n_tokens, :] = row
            self.n_tokens += 1

    def tokenize(self, data: bytes, add_bos: bool = False) -> list[int]:
        assert add_bos is False
        return list(data)

    def detokenize(self, tokens: list[int]) -> bytes:
        return bytes(tokens)


def test_decode_with_wrong_model_warns_or_fails_clearly(tmp_path: Path) -> None:
    """Verify decode_file emits a clear warning when header model != predictor.model_name."""
    lac_path = tmp_path / "encoded.lac"
    sample_text = "Model mismatch warning test."

    enc_predictor = TokenPredictor(
        model_path="model-alpha.gguf",
        llm=_StubLlama(),  # type: ignore[arg-type]
    )
    dec_predictor = TokenPredictor(
        model_path="model-beta.gguf",
        llm=_StubLlama(),  # type: ignore[arg-type]
    )

    encode_text(
        sample_text,
        lac_path,
        enc_predictor,
        console=Console(file=io.StringIO()),
    )

    header_model, _n_tokens, _n_bytes, _chunk_tokens = parse_header(
        lac_path.read_bytes()
    )
    assert header_model == "model-alpha.gguf"
    assert header_model != dec_predictor.model_name

    log_buf = io.StringIO()
    dec_console = Console(file=log_buf, no_color=True)
    decoded = decode_file(lac_path, dec_predictor, console=dec_console)

    warning_output = log_buf.getvalue()
    assert "warning" in warning_output.lower()
    assert "model-alpha.gguf" in warning_output
    assert "model-beta.gguf" in warning_output
    assert decoded == sample_text.encode("utf-8")
