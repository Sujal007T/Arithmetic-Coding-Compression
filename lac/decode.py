"""Token-level decoding pipeline that reconstructs bytes from a LAC2 .lac file."""

from __future__ import annotations

import bisect
import math
from pathlib import Path
import struct
import time

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)

from lac.arithmetic import ArithmeticDecoder, BitReader
from lac.constants import (
    HEADER_SIZE,
    LAC_MAGIC,
    MODEL_FIELD_SIZE,
    PRECISION,
    RESERVED_SIZE,
    SCALE,
)
from lac.predictor import TokenPredictor

_HEADER_STRUCT = struct.Struct(
    f">{len(LAC_MAGIC)}s{MODEL_FIELD_SIZE}sQQI{RESERVED_SIZE}s"
)


class _TrackedBitReader(BitReader):
    """BitReader subclass tracking how many zero-pad bits are read past EOF."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.eof_reads: int = 0

    def read_bit(self) -> int:
        try:
            return super().read_bit()
        except StopIteration:
            self.eof_reads += 1
            raise


def parse_header(data: bytes) -> tuple[str, int, int, int]:
    """Parse the 64-byte LAC2 header written by ``encode.py``.

    Header layout (big-endian):
      - bytes 0..3:   ``LAC_MAGIC`` (``b"LAC2"``)
      - bytes 4..35:  ``model_name`` UTF-8 encoded, null-padded to 32 bytes
      - bytes 36..43: ``n_tokens`` as uint64
      - bytes 44..51: ``n_bytes`` as uint64
      - bytes 52..55: ``chunk_tokens`` as uint32
      - bytes 56..63: 8 reserved zero bytes

    Args:
        data: Raw bytes of at least ``HEADER_SIZE`` (64) bytes.

    Returns:
        Tuple ``(model_name, n_tokens, n_bytes, chunk_tokens)``.

    Raises:
        ValueError: If ``data`` is shorter than ``HEADER_SIZE``, magic bytes do
            not match ``LAC_MAGIC``, or ``chunk_tokens`` is zero.
    """
    if len(data) < HEADER_SIZE:
        raise ValueError(
            f"Truncated or invalid .lac file (expected at least {HEADER_SIZE} bytes, "
            f"got {len(data)})"
        )

    try:
        magic, model_bytes, n_tokens, n_bytes, chunk_tokens, _reserved = (
            _HEADER_STRUCT.unpack_from(data, 0)
        )
    except struct.error as exc:
        raise ValueError(f"Corrupt .lac header: {exc}") from exc

    if magic != LAC_MAGIC:
        raise ValueError("Not a valid .lac file (bad magic bytes)")
    if n_tokens > 0 and chunk_tokens == 0:
        raise ValueError("Invalid .lac header (chunk_tokens cannot be 0)")

    try:
        model_name = model_bytes.split(b"\x00", 1)[0].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corrupt .lac header model name: {exc}") from exc
    return model_name, n_tokens, n_bytes, chunk_tokens


def decode_file(
    input_path: Path,
    predictor: TokenPredictor,
    *,
    console: Console | None = None,
) -> bytes:
    """Decode a LAC2 ``.lac`` compressed file back into original raw bytes.

    Mirrors ``encode_text()`` step-for-step, resetting the predictor at each
    chunk boundary and calling ``advance(token_id)`` after decoding each token.

    Args:
        input_path: Path to the ``.lac`` file to decode.
        predictor: Loaded ``TokenPredictor`` instance matching the encoder.
        console: Optional ``rich`` console for warnings and progress display.

    Returns:
        The recovered raw byte sequence.

    Raises:
        ValueError: If the file header is invalid.
    """
    active_console = console if console is not None else Console(stderr=True)
    raw_data = input_path.read_bytes()

    model_name, n_tokens, n_bytes, chunk_tokens = parse_header(raw_data)
    if model_name != predictor.model_name:
        active_console.print(
            f"[yellow]Warning: file was encoded with model {model_name!r}, "
            f"decoding with {predictor.model_name!r}.[/yellow]"
        )

    payload = raw_data[HEADER_SIZE:]
    if n_tokens > 0 and not payload:
        raise ValueError("Truncated or corrupt .lac file: compressed payload is empty")

    reader = _TrackedBitReader(payload)
    decoder = ArithmeticDecoder(reader)

    tokens: list[int] = []
    total_bits = 0.0
    processed = 0
    start_time = time.perf_counter()

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TextColumn("{task.fields[tps]:.1f} tok/s"),
        TextColumn("{task.fields[bpc]:.3f} bpb"),
        TimeRemainingColumn(),
        console=active_console,
    )

    with progress:
        task_id = progress.add_task(
            "Decoding",
            total=n_tokens,
            tps=0.0,
            bpc=0.0,
        )
        if n_tokens > 0:
            for offset in range(0, n_tokens, chunk_tokens):
                predictor.reset()
                chunk_len = min(chunk_tokens, n_tokens - offset)
                for _ in range(chunk_len):
                    try:
                        cdf = predictor.probs_cdf()
                        value = decoder.decode_symbol(SCALE)
                        token_id = bisect.bisect_right(cdf, value) - 1

                        low_count = cdf[token_id]
                        high_count = cdf[token_id + 1]
                        decoder.update(low_count, high_count, SCALE)
                    except IndexError as exc:
                        raise ValueError(
                            "Corrupt .lac bitstream: decoded symbol index out of range"
                        ) from exc
                    predictor.advance(token_id)
                    tokens.append(token_id)

                    total_bits += math.log2(SCALE / (high_count - low_count))
                    processed += 1

                    elapsed = time.perf_counter() - start_time
                    tps = processed / elapsed if elapsed > 0.0 else 0.0
                    est_bytes = n_bytes * (processed / n_tokens)
                    bpc = total_bits / est_bytes if est_bytes > 0.0 else 0.0
                    progress.update(task_id, advance=1, tps=tps, bpc=bpc)

    if n_tokens > 0 and reader.eof_reads > PRECISION:
        raise ValueError(
            "Truncated or corrupt .lac file: unexpected end of bitstream"
        )

    decoded_bytes = predictor.detokenize(tokens) if tokens else b""
    if len(decoded_bytes) != n_bytes:
        raise ValueError(
            f"Corrupt or truncated .lac file: decoded {len(decoded_bytes)} bytes, "
            f"expected {n_bytes}"
        )
    return decoded_bytes
