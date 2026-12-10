"""Determinism tests verifying bit-exact CPU CDFs across reset/eval cycles."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
import pytest

from lac.predictor import TokenPredictor

load_dotenv()
_MODEL_PATH = os.getenv("MODEL_PATH")


@pytest.mark.skipif(
    not _MODEL_PATH or not Path(_MODEL_PATH).is_file(),
    reason="MODEL_PATH env var is unset or model file is missing",
)
def test_token_predictor_determinism() -> None:
    """Verify identical CDFs for 3 prefixes across interleaved reset/advance runs."""
    prefixes = [
        "",
        "Hello, world!",
        "Call me Ishmael. Some years ago—never mind how long precisely",
    ]
    unrelated_text = "Unrelated context 12345 xyz!"

    with TokenPredictor() as predictor:
        assert predictor.n_gpu_layers == 0

        unrelated_tokens = predictor.tokenize(unrelated_text.encode("utf-8"))

        for prefix in prefixes:
            prefix_tokens = predictor.tokenize(prefix.encode("utf-8"))

            predictor.reset()
            for tok in prefix_tokens:
                predictor.advance(tok)
            cdf_first = predictor.probs_cdf()

            predictor.reset()
            for tok in unrelated_tokens:
                predictor.advance(tok)
            _ = predictor.probs_cdf()

            predictor.reset()
            for tok in prefix_tokens:
                predictor.advance(tok)
            cdf_second = predictor.probs_cdf()

            assert cdf_first == cdf_second
