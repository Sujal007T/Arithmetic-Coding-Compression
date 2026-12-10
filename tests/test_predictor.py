"""Unit tests for TokenPredictor CDF scaling, tie-breaking, and lifecycle."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lac.constants import SCALE
from lac.predictor import TokenPredictor


class _FakeLlama:
    """Minimal in-memory Llama stub for testing TokenPredictor without a GGUF."""

    def __init__(self, logits_seq: list[list[float]]) -> None:
        self._logits_seq = logits_seq
        self._vocab = len(logits_seq[0])
        self.scores = np.zeros((16, self._vocab), dtype=np.float32)
        self.n_tokens = 0
        self.eval_calls: list[list[int]] = []
        self.reset_calls = 0
        self.metadata = {"tokenizer.ggml.bos_token_id": "2"}
        self.model_params = SimpleNamespace(n_gpu_layers=0)

    def n_vocab(self) -> int:
        return self._vocab

    def token_bos(self) -> int:
        return 2

    def reset(self) -> None:
        self.n_tokens = 0
        self.reset_calls += 1

    def eval(self, tokens: list[int]) -> None:
        self.eval_calls.append(list(tokens))
        for _tok in tokens:
            row_idx = min(self.n_tokens, len(self._logits_seq) - 1)
            self.scores[self.n_tokens, :] = np.asarray(
                self._logits_seq[row_idx], dtype=np.float32
            )
            self.n_tokens += 1

    def tokenize(self, data: bytes, add_bos: bool = False) -> list[int]:
        assert add_bos is False
        return list(data)

    def detokenize(self, tokens: list[int]) -> bytes:
        return bytes(tokens)


def test_probs_cdf_sums_to_scale_and_ranks_highest_logit() -> None:
    """Verify probs_cdf sums to SCALE, keeps counts >= 1, and ranks top token."""
    fake = _FakeLlama([[0.0, 5.0, -2.0, 1.0, 0.0]])
    predictor = TokenPredictor(llm=fake)  # type: ignore[arg-type]

    predictor.reset()
    assert fake.reset_calls == 1
    assert fake.eval_calls == [[2]]

    cdf = predictor.probs_cdf()
    assert len(cdf) == 6
    assert cdf[0] == 0
    assert cdf[-1] == SCALE

    counts = [cdf[i + 1] - cdf[i] for i in range(5)]
    assert all(c >= 1 for c in counts)
    assert counts[1] == max(counts)
    assert counts[1] > counts[3] > counts[0] > counts[2]


def test_probs_cdf_equal_logits_deterministic_tie_break() -> None:
    """Verify largest-remainder tie-breaking prefers lower token indices."""
    fake = _FakeLlama([[0.0, 0.0, 0.0]])
    predictor = TokenPredictor(llm=fake)  # type: ignore[arg-type]
    predictor.reset()

    cdf = predictor.probs_cdf()
    counts = [cdf[i + 1] - cdf[i] for i in range(3)]
    assert sum(counts) == SCALE
    # SCALE = 2^24 = 16_777_216 -> 16777216 % 3 == 1 -> index 0 gets +1
    assert counts[0] == counts[1] + 1
    assert counts[1] == counts[2]


def test_probs_cdf_before_reset_raises_runtime_error() -> None:
    """Verify probs_cdf raises RuntimeError if reset() was never called."""
    fake = _FakeLlama([[0.0, 1.0]])
    predictor = TokenPredictor(llm=fake)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="reset"):
        predictor.probs_cdf()


def test_advance_calls_single_token_eval() -> None:
    """Verify advance() calls eval([token_id]) and updates position logits."""
    fake = _FakeLlama([[0.0, 4.0], [4.0, 0.0]])
    predictor = TokenPredictor(llm=fake)  # type: ignore[arg-type]
    predictor.reset()
    cdf0 = predictor.probs_cdf()
    predictor.advance(1)
    assert fake.eval_calls == [[2], [1]]
    cdf1 = predictor.probs_cdf()

    counts0 = [cdf0[i + 1] - cdf0[i] for i in range(2)]
    counts1 = [cdf1[i + 1] - cdf1[i] for i in range(2)]
    assert counts0[1] > counts0[0]
    assert counts1[0] > counts1[1]
