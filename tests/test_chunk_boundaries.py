"""Chunk boundary roundtrip tests around CHUNK_TOKENS."""

from __future__ import annotations

from collections.abc import Iterator
import io
import os
from pathlib import Path

from dotenv import load_dotenv
import pytest
from rich.console import Console

from lac.constants import CHUNK_TOKENS
from lac.decode import decode_file, parse_header
from lac.encode import encode_text
from lac.predictor import TokenPredictor

load_dotenv()
_MODEL_PATH = os.getenv("MODEL_PATH")

pytestmark = pytest.mark.skipif(
    not _MODEL_PATH or not Path(_MODEL_PATH).is_file(),
    reason="MODEL_PATH env var is unset or model file is missing",
)


@pytest.fixture(scope="module")
def predictor() -> Iterator[TokenPredictor]:
    """Load a shared CPU-only TokenPredictor once for chunk boundary tests."""
    with TokenPredictor() as loaded:
        yield loaded


def _build_text_with_token_count(
    predictor: TokenPredictor,
    target_tokens: int,
) -> str:
    """Construct UTF-8 text that tokenizes to exactly ``target_tokens`` tokens."""
    seed = (
        " The quick brown fox jumps over the lazy dog near the riverbank."
        * ((target_tokens // 10) + 5)
    )
    tokens = predictor.tokenize(seed.encode("utf-8"))[:target_tokens]
    text = predictor.detokenize(tokens).decode("utf-8")
    actual = predictor.tokenize(text.encode("utf-8"))
    if len(actual) > target_tokens:
        text = predictor.detokenize(actual[:target_tokens]).decode("utf-8")
        actual = predictor.tokenize(text.encode("utf-8"))

    pad_tokens = [" !", " ?", " .", " ,", " ;", " :"]
    pad_idx = 0
    while len(actual) < target_tokens:
        text += pad_tokens[pad_idx % len(pad_tokens)]
        pad_idx += 1
        actual = predictor.tokenize(text.encode("utf-8"))

    assert len(actual) == target_tokens
    return text


def _verify_boundary_roundtrip(
    tmp_path: Path,
    predictor: TokenPredictor,
    target_tokens: int,
    filename: str,
) -> None:
    """Encode and decode text of ``target_tokens`` tokens and assert exact match."""
    text = _build_text_with_token_count(predictor, target_tokens)
    lac_path = tmp_path / filename
    quiet_console = Console(file=io.StringIO())

    encode_text(text, lac_path, predictor, console=quiet_console)
    _model, n_tokens, _n_bytes, _chunk_tokens = parse_header(lac_path.read_bytes())
    assert n_tokens == target_tokens

    decoded = decode_file(lac_path, predictor, console=quiet_console)
    assert decoded == text.encode("utf-8")


def test_exact_chunk_boundary(tmp_path: Path, predictor: TokenPredictor) -> None:
    """Verify roundtrip when input tokenizes to exactly CHUNK_TOKENS tokens."""
    _verify_boundary_roundtrip(tmp_path, predictor, CHUNK_TOKENS, "exact.lac")


def test_one_token_over_boundary(tmp_path: Path, predictor: TokenPredictor) -> None:
    """Verify roundtrip when input tokenizes to CHUNK_TOKENS + 1 tokens."""
    _verify_boundary_roundtrip(tmp_path, predictor, CHUNK_TOKENS + 1, "over.lac")


def test_one_token_under_boundary(tmp_path: Path, predictor: TokenPredictor) -> None:
    """Verify roundtrip when input tokenizes to CHUNK_TOKENS - 1 tokens."""
    _verify_boundary_roundtrip(tmp_path, predictor, CHUNK_TOKENS - 1, "under.lac")
