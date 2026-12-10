"""Token-level encoding pipeline that compresses text into a LAC2 bitstream file."""

from __future__ import annotations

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

from lac.arithmetic import ArithmeticEncoder, BitWriter
from lac.constants import (
    CHUNK_TOKENS,
    HEADER_SIZE,
    LAC_MAGIC,
    MODEL_FIELD_SIZE,
    RESERVED_SIZE,
    SCALE,
)
from lac.predictor import TokenPredictor
from lac.stats import CompressionStats

_HEADER_STRUCT = struct.Struct(
    f">{len(LAC_MAGIC)}s{MODEL_FIELD_SIZE}sQQI{RESERVED_SIZE}s"
)


def build_header(
    model_name: str,
    n_tokens: int,
    n_bytes: int,
    chunk_tokens: int = CHUNK_TOKENS,
) -> bytes:
    """Build the 64-byte LAC2 binary header for a ``.lac`` compressed file.

    Header layout (big-endian):
      - bytes 0..3:   ``LAC_MAGIC`` (``b"LAC2"``)
      - bytes 4..35:  ``model_name`` UTF-8 encoded, null-padded to 32 bytes
      - bytes 36..43: ``n_tokens`` as uint64
      - bytes 44..51: ``n_bytes`` as uint64
      - bytes 52..55: ``chunk_tokens`` as uint32
      - bytes 56..63: 8 reserved zero bytes

    Args:
        model_name: Identifier of the GGUF model used during encoding.
        n_tokens: Total number of encoded tokens.
        n_bytes: Original UTF-8 byte length.
        chunk_tokens: Number of tokens per KV-cache chunk reset.

    Returns:
        A 64-byte ``bytes`` header object.

    Raises:
        ValueError: If ``n_tokens``, ``n_bytes``, or ``chunk_tokens`` is invalid.
    """
    if n_tokens < 0:
        raise ValueError(f"n_tokens must be non-negative, got {n_tokens}")
    if n_bytes < 0:
        raise ValueError(f"n_bytes must be non-negative, got {n_bytes}")
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")

    model_bytes = model_name.encode("utf-8")[:MODEL_FIELD_SIZE].ljust(
        MODEL_FIELD_SIZE, b"\x00"
    )
    reserved = b"\x00" * RESERVED_SIZE
    header = _HEADER_STRUCT.pack(
        LAC_MAGIC,
        model_bytes,
        n_tokens,
        n_bytes,
        chunk_tokens,
        reserved,
    )
    assert len(header) == HEADER_SIZE
    return header


def encode_text(
    text: str,
    output_path: Path,
    predictor: TokenPredictor,
    *,
    chunk_tokens: int = CHUNK_TOKENS,
    console: Console | None = None,
) -> CompressionStats:
    """Compress ``text`` using ``predictor`` and write a LAC2 ``.lac`` file.

    Tokenizes raw UTF-8 bytes directly (``add_bos=False``), splits tokens into
    chunks of ``chunk_tokens``, resets the predictor at each chunk start, and
    arithmetic-codes each token against ``predictor.probs_cdf()`` before
    advancing the predictor state.

    Args:
        text: Input text to compress.
        output_path: Destination ``Path`` for the ``.lac`` file.
        predictor: Loaded ``TokenPredictor`` instance.
        chunk_tokens: Maximum tokens per KV-cache chunk (default ``CHUNK_TOKENS``).
        console: Optional ``rich`` console for progress display.

    Returns:
        A ``CompressionStats`` summary for the completed encoding run.
    """
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")

    active_console = console if console is not None else Console(stderr=True)
    start_time = time.perf_counter()

    raw_bytes = text.encode("utf-8")
    n_bytes = len(raw_bytes)
    tokens = predictor.tokenize(raw_bytes)
    n_tokens = len(tokens)

    header = build_header(predictor.model_name, n_tokens, n_bytes, chunk_tokens)
    writer = BitWriter()
    encoder = ArithmeticEncoder(writer)

    total_bits = 0.0
    processed = 0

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
            "Encoding",
            total=n_tokens,
            tps=0.0,
            bpc=0.0,
        )
        for offset in range(0, n_tokens, chunk_tokens):
            predictor.reset()
            chunk = tokens[offset : offset + chunk_tokens]
            for token_id in chunk:
                cdf = predictor.probs_cdf()
                low_count = cdf[token_id]
                high_count = cdf[token_id + 1]
                encoder.encode_symbol(low_count, high_count, SCALE)
                predictor.advance(token_id)

                total_bits += math.log2(SCALE / (high_count - low_count))
                processed += 1

                elapsed = time.perf_counter() - start_time
                tps = processed / elapsed if elapsed > 0.0 else 0.0
                est_bytes = n_bytes * (processed / n_tokens) if n_tokens > 0 else 1.0
                bpc = total_bits / est_bytes if est_bytes > 0.0 else 0.0
                progress.update(task_id, advance=1, tps=tps, bpc=bpc)

    encoder.flush()
    payload = writer.flush()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + payload)

    encode_time_sec = time.perf_counter() - start_time
    bits_per_byte = total_bits / n_bytes if n_bytes > 0 else 0.0

    return CompressionStats(
        original_bytes=n_bytes,
        compressed_bytes=len(header) + len(payload),
        n_chars=n_bytes,
        bits_per_char=bits_per_byte,
        model=predictor.model_name,
        encode_time_sec=encode_time_sec,
    )
