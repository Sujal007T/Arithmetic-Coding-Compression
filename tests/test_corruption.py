"""Corruption and malformed-file handling tests."""

from __future__ import annotations

from collections.abc import Iterator
import io
import os
from pathlib import Path
import re

from dotenv import load_dotenv
import pytest
from rich.console import Console

from lac.constants import HEADER_SIZE
from lac.decode import decode_file, parse_header
from lac.encode import build_header, encode_text
from lac.predictor import TokenPredictor

load_dotenv()
_MODEL_PATH = os.getenv("MODEL_PATH")
_MODEL_AVAILABLE = bool(_MODEL_PATH and Path(_MODEL_PATH).is_file())

SAMPLE_TEXT: str = (
    "Telemetry batch #7491-B recorded 19.42 kPa across sensor node K8-alpha "
    "at 04:17:53 UTC while auxiliary valve M3 stayed 63.8% open. Secondary "
    "checksum verification reported 0x9F2A11C4 without packet loss on channel "
    "delta-9, whereas diagnostic probe Q7 logged intermittent drift (+0.084 mV) "
    "during thermal ramp phase 4B. Calibration table entries [14, 29, 88, 103, "
    "219] were archived alongside operator note 'check gasket torque before "
    "next cold-start cycle at facility #12'."
)


@pytest.fixture(scope="module")
def predictor() -> Iterator[TokenPredictor]:
    """Load a shared CPU-only TokenPredictor once for corruption tests."""
    with TokenPredictor() as loaded:
        yield loaded


def test_bad_magic_bytes() -> None:
    """Verify parse_header raises ValueError mentioning 'magic' on bad magic bytes."""
    valid_header = build_header("test-model.gguf", 10, 40)
    corrupted = b"BAD!" + valid_header[4:]
    with pytest.raises(ValueError, match=re.compile(r"magic", re.IGNORECASE)):
        parse_header(corrupted)


@pytest.mark.skipif(
    not _MODEL_AVAILABLE,
    reason="MODEL_PATH env var is unset or model file is missing",
)
def test_truncated_file_raises_clear_error(
    tmp_path: Path,
    predictor: TokenPredictor,
) -> None:
    """Verify truncating the last 10 bytes raises a descriptive ValueError."""
    lac_path = tmp_path / "valid.lac"
    truncated_path = tmp_path / "truncated.lac"
    quiet_console = Console(file=io.StringIO())

    encode_text(SAMPLE_TEXT, lac_path, predictor, console=quiet_console)
    raw = lac_path.read_bytes()
    assert len(raw) > HEADER_SIZE + 10
    truncated_path.write_bytes(raw[:-10])

    with pytest.raises(
        ValueError,
        match=re.compile(r"truncated|corrupt|invalid", re.IGNORECASE),
    ):
        decode_file(truncated_path, predictor, console=quiet_console)


@pytest.mark.skipif(
    not _MODEL_AVAILABLE,
    reason="MODEL_PATH env var is unset or model file is missing",
)
def test_flipped_bit_does_not_crash_silently(
    tmp_path: Path,
    predictor: TokenPredictor,
) -> None:
    """Verify flipping a middle payload bit either raises ValueError or alters output."""
    lac_path = tmp_path / "valid_flip.lac"
    flipped_path = tmp_path / "flipped.lac"
    quiet_console = Console(file=io.StringIO())

    encode_text(SAMPLE_TEXT, lac_path, predictor, console=quiet_console)
    raw = bytearray(lac_path.read_bytes())
    payload_len = len(raw) - HEADER_SIZE
    assert payload_len >= 4
    mid_idx = HEADER_SIZE + payload_len // 2
    raw[mid_idx] ^= 0x01
    flipped_path.write_bytes(bytes(raw))

    try:
        decoded = decode_file(flipped_path, predictor, console=quiet_console)
    except ValueError as exc:
        Console().print(f"Flipped bit raised ValueError: {exc}")
        assert re.search(r"truncated|corrupt|invalid", str(exc), re.IGNORECASE)
    else:
        Console().print(
            f"Flipped bit decoded {len(decoded)} bytes != original"
        )
        assert decoded != SAMPLE_TEXT.encode("utf-8")
