"""Global constants for the LAC arithmetic coder and LAC2 file format."""

from __future__ import annotations

# Arithmetic coder precision
PRECISION: int = 32
FULL: int = 1 << PRECISION  # 2^32 = 4_294_967_296
HALF: int = FULL >> 1  # 2^31
QRTR: int = FULL >> 2  # 2^30

# CDF scaling (must be <= QRTR and > model vocabulary size)
SCALE: int = 1 << 24  # 2^24 = 16_777_216
VOCAB_SIZE: int = 100  # Legacy arithmetic unit test constant

# File format (64-byte LAC2 header)
LAC_MAGIC: bytes = b"LAC2"
HEADER_SIZE: int = 64
MODEL_FIELD_SIZE: int = 32  # bytes, null-padded UTF-8
RESERVED_SIZE: int = 8  # bytes of zeros (4 + 32 + 8 + 8 + 4 + 8 = 64)

# Token-level predictor defaults
CHUNK_TOKENS: int = 500
DEFAULT_N_CTX: int = 2048
DEFAULT_THREADS: int = 8
DEFAULT_N_GPU_LAYERS: int = 0
