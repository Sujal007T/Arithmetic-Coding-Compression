"""End-to-end encode/decode roundtrip tests with TokenPredictor."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
import pytest
from rich.console import Console

from lac.decode import decode_file
from lac.encode import encode_text
from lac.predictor import TokenPredictor

load_dotenv()
_MODEL_PATH = os.getenv("MODEL_PATH")

ROUNDTRIP_TEXT: str = (
    "Hello, World! This is a roundtrip test with Unicode: café — naïve 🚀.\n"
    "Line 2\tindented."
)


@pytest.mark.skipif(
    not _MODEL_PATH or not Path(_MODEL_PATH).is_file(),
    reason="MODEL_PATH env var is unset or model file is missing",
)
def test_encode_decode_roundtrip(tmp_path: Path) -> None:
    """Verify full encode -> decode roundtrip matches original bytes and SHA-256."""
    lac_path = tmp_path / "roundtrip.lac"
    console = Console()

    with TokenPredictor() as predictor:
        stats = encode_text(ROUNDTRIP_TEXT, lac_path, predictor, console=console)
        decoded_bytes = decode_file(lac_path, predictor, console=console)

    expected_bytes = ROUNDTRIP_TEXT.encode("utf-8")
    assert decoded_bytes == expected_bytes
    assert (
        hashlib.sha256(decoded_bytes).hexdigest()
        == hashlib.sha256(expected_bytes).hexdigest()
    )
    console.print(f"Roundtrip achieved {stats.bits_per_char:.3f} bits/byte")
