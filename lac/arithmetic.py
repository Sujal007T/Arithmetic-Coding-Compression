"""Pure-integer 32-bit arithmetic coding primitives and bit-level I/O helpers.

Implements MSB-first bit-stream I/O and fixed-precision integer arithmetic coding
using E1/E2/E3 renormalization with follow-on (pending) bits. All arithmetic
uses exact Python integers with zero floating-point operations.
"""

from __future__ import annotations

from lac.constants import FULL, HALF, PRECISION, QRTR


def _validate_total(cum_total: int) -> None:
    """Validate that cum_total fits within fixed-precision coder limits."""
    if cum_total <= 0 or cum_total > QRTR:
        raise ValueError(f"cum_total must be in [1, {QRTR}], got {cum_total}")


def _narrow_interval(
    low: int,
    high: int,
    cum_low: int,
    cum_high: int,
    cum_total: int,
) -> tuple[int, int]:
    """Validate symbol bounds and compute the narrowed [low, high] interval."""
    _validate_total(cum_total)
    if not (0 <= cum_low < cum_high <= cum_total):
        raise ValueError(
            f"Invalid symbol bounds [{cum_low}, {cum_high}) for total {cum_total}"
        )
    range_ = high - low + 1
    new_high = low + (range_ * cum_high // cum_total) - 1
    new_low = low + (range_ * cum_low // cum_total)
    return new_low, new_high


class BitWriter:
    """Packs individual bits MSB-first into a byte buffer."""

    def __init__(self) -> None:
        """Initialize an empty bit writer buffer."""
        self._buf = bytearray()
        self._byte: int = 0
        self._bit_pos: int = 7

    def write_bit(self, bit: int) -> None:
        """Append a single bit (0 or 1) MSB-first and flush full bytes.

        Args:
            bit: Integer bit value, must be 0 or 1.

        Raises:
            ValueError: If ``bit`` is not 0 or 1.
        """
        if bit not in (0, 1):
            raise ValueError(f"bit must be 0 or 1, got {bit}")
        if bit:
            self._byte |= 1 << self._bit_pos
        self._bit_pos -= 1
        if self._bit_pos < 0:
            self._buf.append(self._byte)
            self._byte = 0
            self._bit_pos = 7

    def flush(self) -> bytes:
        """Pad any remaining bits in the current byte with zeros and return bytes.

        Returns:
            The accumulated byte-aligned payload.
        """
        if self._bit_pos < 7:
            self._buf.append(self._byte)
            self._byte = 0
            self._bit_pos = 7
        return bytes(self._buf)


class BitReader:
    """Reads individual bits MSB-first from an immutable byte buffer."""

    def __init__(self, data: bytes) -> None:
        """Initialize the bit reader over a byte buffer.

        Args:
            data: Byte-aligned bitstream to read from.
        """
        self._data = data
        self._byte_pos: int = 0
        self._bit_pos: int = 7

    def read_bit(self) -> int:
        """Return the next bit (0 or 1) MSB-first from the buffer.

        Returns:
            The next bit value (0 or 1).

        Raises:
            StopIteration: When all bits in the buffer have been exhausted.
        """
        if self._byte_pos >= len(self._data):
            raise StopIteration
        bit = (self._data[self._byte_pos] >> self._bit_pos) & 1
        self._bit_pos -= 1
        if self._bit_pos < 0:
            self._bit_pos = 7
            self._byte_pos += 1
        return bit


class ArithmeticEncoder:
    """Fixed-precision 32-bit integer arithmetic encoder with E1/E2/E3 scaling."""

    def __init__(self, writer: BitWriter) -> None:
        """Initialize the arithmetic encoder targeting a BitWriter.

        Args:
            writer: BitWriter instance receiving encoded output bits.
        """
        self._writer = writer
        self._low: int = 0
        self._high: int = FULL - 1
        self._pending: int = 0

    def _emit_bit(self, bit: int) -> None:
        """Emit a resolved bit followed by any pending opposite E3 bits."""
        self._writer.write_bit(bit)
        opposite = 1 - bit
        while self._pending > 0:
            self._writer.write_bit(opposite)
            self._pending -= 1

    def encode_symbol(self, cum_low: int, cum_high: int, cum_total: int) -> None:
        """Encode one symbol given its cumulative frequency interval.

        Narrows the active integer interval ``[low, high]`` to the sub-interval
        corresponding to ``[cum_low, cum_high)`` out of ``cum_total``, then
        applies E1/E2/E3 renormalization to emit resolved bits and track
        follow-on bits.

        Args:
            cum_low: Inclusive cumulative lower count in ``[0, cum_total)``.
            cum_high: Exclusive cumulative upper count in ``(cum_low, cum_total]``.
            cum_total: Total cumulative count across the vocabulary (``<= QRTR``).

        Raises:
            ValueError: If bounds are invalid or ``cum_total`` exceeds ``QRTR``.
        """
        self._low, self._high = _narrow_interval(
            self._low, self._high, cum_low, cum_high, cum_total
        )

        while True:
            if self._high < HALF:
                self._emit_bit(0)
                self._low = self._low << 1
                self._high = (self._high << 1) | 1
            elif self._low >= HALF:
                self._emit_bit(1)
                self._low = (self._low - HALF) << 1
                self._high = ((self._high - HALF) << 1) | 1
            elif self._low >= QRTR and self._high < 3 * QRTR:
                self._pending += 1
                self._low = (self._low - QRTR) << 1
                self._high = ((self._high - QRTR) << 1) | 1
            else:
                break

    def flush(self) -> None:
        """Emit final disambiguating bits to resolve the remaining interval.

        After calling ``flush()``, call ``writer.flush()`` to obtain the
        byte-aligned compressed payload.
        """
        self._pending += 1
        if self._low < QRTR:
            self._emit_bit(0)
        else:
            self._emit_bit(1)


class ArithmeticDecoder:
    """Fixed-precision 32-bit integer arithmetic decoder with E1/E2/E3 scaling."""

    def __init__(self, reader: BitReader) -> None:
        """Initialize the arithmetic decoder and prime its 32-bit value register.

        Args:
            reader: BitReader instance supplying compressed input bits.
        """
        self._reader = reader
        self._low: int = 0
        self._high: int = FULL - 1
        self._value: int = 0
        for _ in range(PRECISION):
            self._value = (self._value << 1) | self._read_bit_or_zero()

    def _read_bit_or_zero(self) -> int:
        """Read the next bit from the reader, returning 0 once exhausted."""
        try:
            return self._reader.read_bit()
        except StopIteration:
            return 0

    def decode_symbol(self, cum_total: int) -> int:
        """Compute the cumulative count value mapped by the current code state.

        The caller should binary-search the CDF with the returned value to
        locate the decoded symbol, and then immediately call ``update()`` with
        that symbol's cumulative bounds.

        Args:
            cum_total: Total cumulative count across the vocabulary (``<= QRTR``).

        Returns:
            An integer value in ``[0, cum_total)`` falling inside the encoded
            symbol's ``[cum_low, cum_high)`` interval.

        Raises:
            ValueError: If ``cum_total`` is outside ``[1, QRTR]``.
        """
        _validate_total(cum_total)
        range_ = self._high - self._low + 1
        return ((self._value - self._low + 1) * cum_total - 1) // range_

    def update(self, cum_low: int, cum_high: int, cum_total: int) -> None:
        """Narrow the decoder interval to the decoded symbol and renormalize.

        Must be called immediately after ``decode_symbol()`` with the exact
        cumulative bounds ``[cum_low, cum_high)`` of the identified symbol.

        Args:
            cum_low: Inclusive cumulative lower count in ``[0, cum_total)``.
            cum_high: Exclusive cumulative upper count in ``(cum_low, cum_total]``.
            cum_total: Total cumulative count across the vocabulary (``<= QRTR``).

        Raises:
            ValueError: If bounds are invalid or ``cum_total`` exceeds ``QRTR``.
        """
        self._low, self._high = _narrow_interval(
            self._low, self._high, cum_low, cum_high, cum_total
        )

        while True:
            if self._high < HALF:
                self._low = self._low << 1
                self._high = (self._high << 1) | 1
                self._value = (self._value << 1) | self._read_bit_or_zero()
            elif self._low >= HALF:
                self._low = (self._low - HALF) << 1
                self._high = ((self._high - HALF) << 1) | 1
                self._value = ((self._value - HALF) << 1) | self._read_bit_or_zero()
            elif self._low >= QRTR and self._high < 3 * QRTR:
                self._low = (self._low - QRTR) << 1
                self._high = ((self._high - QRTR) << 1) | 1
                self._value = ((self._value - QRTR) << 1) | self._read_bit_or_zero()
            else:
                break
