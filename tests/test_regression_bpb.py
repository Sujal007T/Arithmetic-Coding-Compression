"""Regression guard ensuring compression bits-per-byte stays below threshold."""

from __future__ import annotations

import io
import os
from pathlib import Path

from dotenv import load_dotenv
import pytest
from rich.console import Console

from lac.encode import encode_text
from lac.predictor import TokenPredictor

load_dotenv()
_MODEL_PATH = os.getenv("MODEL_PATH")

BPB_THRESHOLD: float = 1.5

PROSE_SAMPLE: str = (
    "Every morning before sunrise, the baker opens the wooden shutters of the "
    "corner shop and lets the cool autumn air drift across the flour-dusted "
    "counters. By the time the first commuters walk past the window, warm loaves "
    "of sourdough and braided rye are cooling on wire racks beside steaming pots "
    "of dark roast coffee. Neighbors pause on the brick sidewalk to exchange a "
    "few quiet words about the forecast, tuck paper bags under their arms, and "
    "head down the quiet avenue toward the train station as the streetlights "
    "flicker off one by one."
)


@pytest.mark.skipif(
    not _MODEL_PATH or not Path(_MODEL_PATH).is_file(),
    reason="MODEL_PATH env var is unset or model file is missing",
)
def test_bpb_stays_under_threshold(tmp_path: Path) -> None:
    """Verify compression on ~500 bytes of English prose stays below 1.5 bpb."""
    assert 450 <= len(PROSE_SAMPLE.encode("utf-8")) <= 600
    lac_path = tmp_path / "regression.lac"

    with TokenPredictor() as predictor:
        stats = encode_text(
            PROSE_SAMPLE,
            lac_path,
            predictor,
            console=Console(file=io.StringIO()),
        )

    Console().print(
        f"Regression prose ({stats.original_bytes} B): "
        f"{stats.bits_per_char:.3f} bpb"
    )
    assert stats.bits_per_char < BPB_THRESHOLD
