"""Compression statistics dataclass, Rich table reporting, and file comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

from rich.console import Console
from rich.table import Table

from lac.constants import (
    HEADER_SIZE,
    LAC_MAGIC,
    MODEL_FIELD_SIZE,
    RESERVED_SIZE,
)

GZIP_BASELINE_BPC: float = 2.5
SHANNON_LIMIT_BPC: float = 1.0
BITS_PER_BYTE: int = 8

_HEADER_STRUCT = struct.Struct(
    f">{len(LAC_MAGIC)}s{MODEL_FIELD_SIZE}sQQI{RESERVED_SIZE}s"
)


@dataclass
class CompressionStats:
    """Summary statistics produced by an encoding run or file comparison."""

    original_bytes: int
    compressed_bytes: int
    n_chars: int
    bits_per_char: float
    model: str
    encode_time_sec: float

    @property
    def ratio(self) -> float:
        """Return compressed-to-original size ratio."""
        if self.original_bytes <= 0:
            return 0.0
        return self.compressed_bytes / self.original_bytes

    @property
    def space_saving(self) -> float:
        """Return fraction of original size saved (1 - ratio)."""
        if self.original_bytes <= 0:
            return 0.0
        return 1.0 - self.ratio

    @property
    def vs_gzip(self) -> float:
        """Return compression factor relative to a 2.5 bits/char gzip baseline."""
        if self.bits_per_char <= 0.0:
            return 0.0
        return GZIP_BASELINE_BPC / self.bits_per_char

    @property
    def vs_gzip_estimate(self) -> float:
        """Return estimated compression factor relative to gzip (~2.5 bits/char)."""
        return self.vs_gzip


def print_stats_table(
    stats: CompressionStats,
    console: Console | None = None,
) -> None:
    """Render compression metrics in a formatted Rich table.

    Args:
        stats: ``CompressionStats`` instance to display.
        console: Optional ``rich.console.Console`` target (defaults to stdout).
    """
    active_console = console if console is not None else Console()

    table = Table(title="LAC Compression Statistics", show_header=True)
    table.add_column("Metric", style="bold cyan", no_wrap=True)
    table.add_column("Value", style="white", justify="right")

    table.add_row("Original size", f"{stats.original_bytes:,} bytes")
    table.add_row("Compressed size", f"{stats.compressed_bytes:,} bytes")
    table.add_row("Compression ratio", f"{stats.ratio:.4f}")
    table.add_row("Space saving", f"{stats.space_saving * 100:.2f}%")
    table.add_row("Bits per byte", f"{stats.bits_per_char:.3f} bpb")
    table.add_row(
        "Shannon limit estimate (English LLM)",
        f"~{SHANNON_LIMIT_BPC:.2f} bpb",
    )
    table.add_row("Estimated vs gzip (2.5 bpb)", f"{stats.vs_gzip_estimate:.2f}x")
    table.add_row("Model used", stats.model)
    table.add_row("Encode time", f"{stats.encode_time_sec:.2f} s")

    active_console.print(table)


def compare_files(original: Path, compressed: Path) -> CompressionStats:
    """Compare an original text file and a compressed LAC2 ``.lac`` file.

    Reads both files from disk, parses the 64-byte ``.lac`` header for the
    model name and original byte count, and computes ``bits_per_char`` from
    the compressed file size.

    Args:
        original: Path to the original uncompressed file.
        compressed: Path to the compressed ``.lac`` file.

    Returns:
        A ``CompressionStats`` instance summarizing the size comparison.

    Raises:
        ValueError: If ``compressed`` is not a valid LAC2 ``.lac`` file.
    """
    orig_data = original.read_bytes()
    comp_data = compressed.read_bytes()

    if len(comp_data) < HEADER_SIZE:
        raise ValueError(
            f"Not a valid .lac file (expected at least {HEADER_SIZE} bytes, "
            f"got {len(comp_data)})"
        )

    magic, model_bytes, _n_tokens, n_bytes, _chunk_tokens, _reserved = (
        _HEADER_STRUCT.unpack_from(comp_data, 0)
    )
    if magic != LAC_MAGIC:
        raise ValueError("Not a valid .lac file (bad magic bytes)")

    model_name = model_bytes.split(b"\x00", 1)[0].decode("utf-8")
    original_bytes = len(orig_data)
    compressed_bytes = len(comp_data)
    denom = n_bytes if n_bytes > 0 else original_bytes
    bits_per_byte = (
        (compressed_bytes * BITS_PER_BYTE) / denom if denom > 0 else 0.0
    )

    return CompressionStats(
        original_bytes=original_bytes,
        compressed_bytes=compressed_bytes,
        n_chars=denom,
        bits_per_char=bits_per_byte,
        model=model_name,
        encode_time_sec=0.0,
    )
