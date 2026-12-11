"""Edge-case roundtrip tests (empty, 1-byte, whitespace, repeated character)."""

from __future__ import annotations

from collections.abc import Iterator
import io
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

pytestmark = pytest.mark.skipif(
    not _MODEL_PATH or not Path(_MODEL_PATH).is_file(),
    reason="MODEL_PATH env var is unset or model file is missing",
)

LOW_BPB_THRESHOLD: float = 1.0


@pytest.fixture(scope="module")
def predictor() -> Iterator[TokenPredictor]:
    """Load a shared CPU-only TokenPredictor once for edge-case tests."""
    with TokenPredictor() as loaded:
        yield loaded


def test_empty_file(tmp_path: Path, predictor: TokenPredictor) -> None:
    """Verify encoding and decoding an empty payload (b'') roundtrips to b''."""
    lac_path = tmp_path / "empty.lac"
    quiet_console = Console(file=io.StringIO())

    encode_text("", lac_path, predictor, console=quiet_console)
    decoded = decode_file(lac_path, predictor, console=quiet_console)
    assert decoded == b""


def test_single_byte(tmp_path: Path, predictor: TokenPredictor) -> None:
    """Verify encoding and decoding a 1-byte input produces an exact match."""
    text = "A"
    lac_path = tmp_path / "single.lac"
    quiet_console = Console(file=io.StringIO())

    encode_text(text, lac_path, predictor, console=quiet_console)
    decoded = decode_file(lac_path, predictor, console=quiet_console)
    assert decoded == b"A"


def test_pure_whitespace(tmp_path: Path, predictor: TokenPredictor) -> None:
    """Verify roundtrip on 200 bytes of spaces/newlines and record bits/byte."""
    text = "    \n" * 40
    assert len(text.encode("utf-8")) == 200

    lac_path = tmp_path / "whitespace.lac"
    console = Console()

    stats = encode_text(text, lac_path, predictor, console=Console(file=io.StringIO()))
    decoded = decode_file(lac_path, predictor, console=Console(file=io.StringIO()))

    assert decoded == text.encode("utf-8")
    console.print(f"Pure whitespace (200 B) achieved {stats.bits_per_char:.3f} bpb")


def test_repeated_character(tmp_path: Path, predictor: TokenPredictor) -> None:
    """Verify 500 repeated characters roundtrip cleanly with very low bits/byte."""
    text = "a" * 500
    assert len(text.encode("utf-8")) == 500

    lac_path = tmp_path / "repeated.lac"
    console = Console()

    stats = encode_text(text, lac_path, predictor, console=Console(file=io.StringIO()))
    decoded = decode_file(lac_path, predictor, console=Console(file=io.StringIO()))

    assert decoded == text.encode("utf-8")
    console.print(f"Repeated char (500 B) achieved {stats.bits_per_char:.3f} bpb")
    assert stats.bits_per_char < LOW_BPB_THRESHOLD
