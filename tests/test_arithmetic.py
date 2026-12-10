"""Unit tests for integer arithmetic coding and bit I/O."""

from __future__ import annotations

import bisect
import random

from lac.arithmetic import (
    ArithmeticDecoder,
    ArithmeticEncoder,
    BitReader,
    BitWriter,
)
from lac.constants import FULL, HALF, PRECISION, QRTR, SCALE, VOCAB_SIZE

NUM_RANDOM_BIT_SEQUENCES: int = 100


def _build_cdf(counts: list[int]) -> list[int]:
    """Build a cumulative distribution list from integer symbol counts."""
    cdf = [0]
    running = 0
    for count in counts:
        running += count
        cdf.append(running)
    return cdf


def _roundtrip_symbols(cdf: list[int], symbols: list[int]) -> list[int]:
    """Encode a symbol sequence using ``cdf`` and decode it back."""
    total = cdf[-1]
    writer = BitWriter()
    encoder = ArithmeticEncoder(writer)
    for sym in symbols:
        encoder.encode_symbol(cdf[sym], cdf[sym + 1], total)
    encoder.flush()
    payload = writer.flush()

    reader = BitReader(payload)
    decoder = ArithmeticDecoder(reader)
    decoded: list[int] = []
    for _ in range(len(symbols)):
        val = decoder.decode_symbol(total)
        sym = bisect.bisect_right(cdf, val) - 1
        decoder.update(cdf[sym], cdf[sym + 1], total)
        decoded.append(sym)
    return decoded


def test_bitwriter_bitreader_roundtrip() -> None:
    """Verify BitWriter and BitReader roundtrip 100 random bit sequences."""
    rng = random.Random(42)
    for _ in range(NUM_RANDOM_BIT_SEQUENCES):
        length = rng.randint(1, 128)
        bits = [rng.randint(0, 1) for _ in range(length)]
        writer = BitWriter()
        for bit in bits:
            writer.write_bit(bit)
        data = writer.flush()

        reader = BitReader(data)
        read_bits = [reader.read_bit() for _ in range(length)]
        assert read_bits == bits


def test_bitwriter_flush_alignment() -> None:
    """Verify BitWriter.flush zero-pads partial bytes MSB-first."""
    writer = BitWriter()
    for bit in (1, 0, 1):
        writer.write_bit(bit)
    result = writer.flush()
    assert len(result) == 1
    assert result[0] == 160


def test_encoder_decoder_uniform() -> None:
    """Verify arithmetic coder roundtrip over a 4-symbol uniform CDF."""
    assert FULL == 1 << PRECISION
    assert HALF == FULL >> 1
    assert QRTR == FULL >> 2

    counts = [SCALE // 4] * 4
    cdf = _build_cdf(counts)
    expected_step = SCALE // 4
    assert cdf == [0, expected_step, 2 * expected_step, 3 * expected_step, SCALE]

    symbols = [0, 1, 2, 3, 0, 2, 1, 3, 0, 0, 2, 2, 1, 3, 1, 2, 3, 0, 1, 2]
    assert _roundtrip_symbols(cdf, symbols) == symbols


def test_encoder_decoder_skewed() -> None:
    """Verify arithmetic coder roundtrip with one symbol at ~99% probability."""
    counts = [
        SCALE - 3 * (SCALE // 10000),
        SCALE // 10000,
        SCALE // 20000,
        SCALE // 20000,
    ]
    counts[-1] += SCALE - sum(counts)
    assert sum(counts) == SCALE
    cdf = _build_cdf(counts)

    symbols = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 2, 3, 0, 0, 0, 0, 1, 2, 3,
    ]
    assert _roundtrip_symbols(cdf, symbols) == symbols


def test_encoder_decoder_single_symbol() -> None:
    """Verify roundtrip for a length-1 sequence on a VOCAB_SIZE-wide CDF."""
    counts = [SCALE - (VOCAB_SIZE - 1)] + [1] * (VOCAB_SIZE - 1)
    assert len(counts) == VOCAB_SIZE
    assert sum(counts) == SCALE
    cdf = _build_cdf(counts)

    assert _roundtrip_symbols(cdf, [0]) == [0]
