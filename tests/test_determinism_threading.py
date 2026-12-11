"""Threading determinism test comparing CDFs across CPU thread counts."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
import pytest

from lac.predictor import TokenPredictor

load_dotenv()
_MODEL_PATH = os.getenv("MODEL_PATH")

FIXED_CONTEXT: str = "Call me Ishmael. Some years ago"


def _compute_cdf_for_threads(n_threads: int) -> list[int]:
    """Load a fresh TokenPredictor with ``n_threads`` and return CDF for FIXED_CONTEXT."""
    with TokenPredictor(n_threads=n_threads) as predictor:
        assert predictor.n_threads == n_threads
        assert predictor.n_gpu_layers == 0
        tokens = predictor.tokenize(FIXED_CONTEXT.encode("utf-8"))
        predictor.reset()
        for tok in tokens:
            predictor.advance(tok)
        return predictor.probs_cdf()


@pytest.mark.skipif(
    not _MODEL_PATH or not Path(_MODEL_PATH).is_file(),
    reason="MODEL_PATH env var is unset or model file is missing",
)
def test_same_result_across_thread_counts() -> None:
    """Verify probs_cdf() produces identical CDFs for THREADS=1 and THREADS=8."""
    cdf_t1 = _compute_cdf_for_threads(1)
    cdf_t8 = _compute_cdf_for_threads(8)
    assert cdf_t1 == cdf_t8
