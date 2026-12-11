# LAC — LLM Arithmetic Coder
## Architecture & Contracts Reference
> This document is the single source of truth for all implementation.
> Every file in this project must conform to the interfaces, constants,
> and naming defined here. Never deviate without updating this doc first.

---

## 1. Project Purpose

Compress text using an in-process local GGUF LLM (`llama_cpp.Llama`) paired with
32-bit integer arithmetic coding. Raw UTF-8 bytes are tokenized via the model's
byte-level BPE tokenizer, and the model's next-token probability distributions
drive the arithmetic coder to produce a single bitstream.

Both encoder and decoder run identically on CPU (`n_gpu_layers=0`) with the
exact same GGUF model — prediction quality directly determines compression
ratio.

Target hardware: MacBook Air M5, 24 GB RAM. Tested model:
`Qwen2.5-7B.Q4_K_M.gguf` (~4.5 GB, base model).

---

## 2. Module Dependency Graph

```
cli.py
  ├── encode.py
  │     ├── arithmetic.py   (ArithmeticEncoder, BitWriter)
  │     ├── predictor.py    (TokenPredictor)
  │     ├── stats.py        (CompressionStats)
  │     └── constants.py
  ├── decode.py
  │     ├── arithmetic.py   (ArithmeticDecoder, BitReader)
  │     ├── predictor.py    (TokenPredictor)
  │     └── constants.py
  └── stats.py
        └── constants.py
```

**Allowed imports only** — no module may import from a module above it in this
graph. `arithmetic.py` imports only from `constants.py` and stdlib. `vocab.py`
is a legacy placeholder retained without active callers.

---

## 3. Global Constants
> Defined ONCE in `lac/constants.py`. Every other module imports from here.
> Never redefine them locally.

```python
# Arithmetic coder precision
PRECISION = 32
FULL      = 1 << PRECISION   # 2^32 = 4_294_967_296
HALF      = FULL >> 1        # 2^31
QRTR      = FULL >> 2        # 2^30

# CDF scaling (must satisfy SCALE <= QRTR and SCALE > model vocab size)
SCALE      = 1 << 24         # 2^24 = 16_777_216
VOCAB_SIZE = 100             # Legacy arithmetic unit test constant

# File format (64-byte LAC2 header)
LAC_MAGIC        = b"LAC2"
HEADER_SIZE      = 64        # bytes
MODEL_FIELD_SIZE = 32        # bytes, null-padded UTF-8
RESERVED_SIZE    = 8         # bytes of zeros

# Token-level predictor defaults
CHUNK_TOKENS         = 500   # tokens per KV-cache chunk reset
DEFAULT_N_CTX        = 2048
DEFAULT_THREADS      = 8
DEFAULT_N_GPU_LAYERS = 0
```

---

## 4. Tokenization & CDF Contract
> Handled directly via `llama_cpp.Llama` in `lac/predictor.py`.

Text is encoded as UTF-8 bytes and tokenized natively using byte-level BPE:
`llm.tokenize(text.encode("utf-8"), add_bos=False)`. Decoding reconstructs raw
bytes via `llm.detokenize(tokens)`.

Because byte-level BPE covers all 256 byte values natively:
- There is **no** fixed character vocabulary or end-of-message sentinel
  character (`n_tokens` is stored explicitly in the header).
- There is **no** out-of-vocabulary (OOV) replacement or Gutenberg boilerplate
  stripping — arbitrary UTF-8 text is preserved byte-for-byte.

```python
# CDF contract (V = llm.n_vocab(), e.g. 152_064 for Qwen2.5-7B):
# counts : list[int], len == V, all(c >= 1), sum == SCALE
# cdf    : list[int], len == V + 1
#          cdf[0] = 0
#          cdf[i] = sum(counts[0..i-1])
#          cdf[V] = SCALE
```

---

## 5. Arithmetic Coder Contract
> Defined in `lac/arithmetic.py`. Pure integer arithmetic, zero floats.

### Encoder interface
```python
class ArithmeticEncoder:
    def encode_symbol(
        self,
        cum_low:   int,   # cdf[token_id]     — inclusive lower bound
        cum_high:  int,   # cdf[token_id + 1] — exclusive upper bound
        cum_total: int,   # always SCALE
    ) -> None: ...

    def flush(self) -> None: ...
    # After flush(), call writer.flush() to get the final bytes.
```

### Decoder interface
```python
class ArithmeticDecoder:
    def decode_symbol(self, cum_total: int) -> int:
        # Returns the integer value in [0, cum_total) that the current
        # bitstream state maps to. Caller binary-searches the CDF.
        ...

    def update(
        self,
        cum_low:   int,
        cum_high:  int,
        cum_total: int,
    ) -> None:
        # Must be called immediately after decode_symbol, with the
        # bounds of the symbol that was identified.
        ...
```

### E1/E2/E3 renormalisation (required implementation detail)
```
E1 (low half):  high < HALF                → emit 0, scale up, flush pending
E2 (high half): low >= HALF                → emit 1, scale up, flush pending
E3 (middle):    low >= QRTR and high < 3*QRTR → increment pending counter,
                                             shift out the second bit, keep going
Pending bits: when emitting a 0 after E1, emit pending×1 bits; vice versa for E2.
```

---

## 6. LLM Predictor Contract
> Defined in `lac/predictor.py`.

```python
class TokenPredictor:
    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        n_ctx:     int = DEFAULT_N_CTX,
        n_threads: int | None = None,
    ) -> None: ...

    def reset(self) -> None: ...
    # Calls llm.reset(), then llm.eval([bos_token]) using metadata
    # tokenizer.ggml.bos_token_id (fallback llm.token_bos() / 151643).

    def probs_cdf(self) -> list[int]: ...
    # Takes scores[n_tokens - 1], computes float64 softmax (subtract max),
    # sets counts = 1 + floor(p * (SCALE - V)), distributes remaining deficit
    # via largest remainder with ascending index tie-break, returns CDF[V + 1].

    def advance(self, token_id: int) -> None: ...
    # Calls llm.eval([token_id]).
```

**Mandatory CPU-only determinism (`n_gpu_layers=0`):**
`llama_cpp.Llama` is initialized with `n_gpu_layers=0`, `logits_all=True`,
`seed=0`, and fixed `n_threads`. GPU/Metal floating-point kernels are not
bit-exact across separate calls and KV-cache states; even a 1-ULP shift in
logits changes a quantized CDF count and corrupts every subsequent symbol in
the arithmetic stream. CPU inference ensures encoder and decoder produce
bit-identical CDFs for identical token prefixes.

Encoder and decoder must execute the exact same sequence of single-token
`eval([token_id])` calls with the same `n_threads` and `n_gpu_layers=0`.

---

## 7. File Format Contract (LAC2)
> Written by `encode.py`, read by `decode.py`. Must match exactly.

```
Offset  Size  Type            Field
------  ----  ------          -----
0       4     bytes           magic = b"LAC2"
4       32    UTF-8 + \x00    model_name (null-padded to 32 bytes)
36      8     uint64 BE       n_tokens (total encoded tokens)
44      8     uint64 BE       n_bytes (original UTF-8 byte count)
52      4     uint32 BE       chunk_tokens (tokens per KV-cache chunk reset)
56      8     bytes           reserved = b"\x00" * 8
64      N     bytes           compressed bitstream (byte-aligned, zero-padded)
```

Total header = 64 bytes (`HEADER_SIZE`). Payload starts at byte 64.

---

## 8. Encode Pipeline Contract
> `encode.py` — `encode_text()` function signature and step order.

```python
def encode_text(
    text:         str,
    output_path:  Path,
    predictor:    TokenPredictor,
    *,
    chunk_tokens: int = CHUNK_TOKENS,
    console:      Console | None = None,
) -> CompressionStats:
```

**Chunking & step order:**
1. Encode `raw_bytes = text.encode("utf-8")`, record `n_bytes = len(raw_bytes)`.
2. Tokenize via `tokens = predictor.tokenize(raw_bytes)` (`add_bos=False`).
3. Build 64-byte `LAC2` header with `predictor.model_name`, `len(tokens)`,
   `n_bytes`, and `chunk_tokens`.
4. Initialize `BitWriter` and `ArithmeticEncoder(writer)`.
5. Split `tokens` into chunks of `chunk_tokens` (`CHUNK_TOKENS = 500`).
6. At the start of each chunk, call `predictor.reset()` (evaluates BOS).
7. For each `token_id` in the chunk:
   - `cdf = predictor.probs_cdf()`
   - `encoder.encode_symbol(cdf[token_id], cdf[token_id + 1], SCALE)`
   - `predictor.advance(token_id)`
   - Accumulate `total_bits += log2(SCALE / (cdf[token_id + 1] - cdf[token_id]))`
8. Call `encoder.flush()`, then `payload = writer.flush()`.
9. Write `header + payload` to `output_path` and return `CompressionStats`.

---

## 9. Decode Pipeline Contract
> `decode.py` — `decode_file()` function signature and step order.

```python
def decode_file(
    input_path: Path,
    predictor:  TokenPredictor,
    *,
    console:    Console | None = None,
) -> bytes:
```

**Step order (must mirror encode exactly):**
1. Read file; parse `LAC2` header → `(model_name, n_tokens, n_bytes, chunk_tokens)`.
2. Warn via `rich` if `model_name != predictor.model_name` (do not crash).
3. Initialize `BitReader(payload)` and `ArithmeticDecoder(reader)`.
4. Iterate `offset` over `range(0, n_tokens, chunk_tokens)`:
   - Call `predictor.reset()` at each chunk boundary.
   - For each of `min(chunk_tokens, n_tokens - offset)` tokens:
     - `cdf = predictor.probs_cdf()`
     - `value = decoder.decode_symbol(SCALE)`
     - `token_id = bisect.bisect_right(cdf, value) - 1`
     - `decoder.update(cdf[token_id], cdf[token_id + 1], SCALE)`
     - `predictor.advance(token_id)`
     - Append `token_id` to `tokens`.
5. Detokenize `tokens` via `predictor.detokenize(tokens)` (or `b""` if empty).
6. Warn if `len(decoded_bytes) != n_bytes`; return `decoded_bytes`.

**Critical:** `reset()` boundaries and single-token `advance()` calls in decode
must match encode identically. Any divergence corrupts the remaining stream.

---

## 10. Stats Contract
> `lac/stats.py`

```python
@dataclass
class CompressionStats:
    original_bytes:   int
    compressed_bytes: int    # header + payload
    n_chars:          int    # original byte count
    bits_per_char:    float  # bits per original byte
    model:            str
    encode_time_sec:  float

    # Derived properties:
    # ratio            = compressed_bytes / original_bytes
    # space_saving     = 1 - ratio
    # vs_gzip          = 2.5 / bits_per_char   (gzip baseline: 2.5 bpb)
    # vs_gzip_estimate = vs_gzip
```

---

## 11. Environment Variables
> Loaded via `python-dotenv` in `predictor.py` and `cli.py`.

```
MODEL_PATH = "./models/Qwen2.5-7B.Q4_K_M.gguf"   # path to local GGUF file
THREADS    = 8                                   # CPU thread count
```

---

## 12. Error Handling Policy

| Situation | Behaviour |
|---|---|
| `MODEL_PATH` unset | `ValueError` instructing user to set `MODEL_PATH` or pass `--model-path` |
| GGUF file missing | `FileNotFoundError` with resolved path |
| `probs_cdf()` before `reset()` | `RuntimeError("TokenPredictor.reset() must be called before probs_cdf().")` |
| File magic mismatch | `ValueError("Not a valid .lac file (bad magic bytes)")` |
| Model filename mismatch on decode | Warning via `rich.console.Console` (continues decoding) |
| Decoded byte count mismatch | Warning via `rich.console.Console` with expected vs actual bytes |

---

## 13. Testing Contracts

```
tests/test_arithmetic.py
  Tests BitWriter/BitReader (100 random sequences + flush alignment) and
  ArithmeticEncoder/ArithmeticDecoder (uniform, skewed ~99%, length-1).

tests/test_predictor.py
  Uses an in-memory _FakeLlama stub (no GGUF required) to test probs_cdf()
  sum == SCALE, counts >= 1, highest-logit ranking, tie-break determinism,
  reset() requirement, and single-token advance().

tests/test_determinism.py
  Tests 3 prefixes with interleaved reset/advance sequences and asserts
  identical CDFs and n_gpu_layers == 0. Skips if MODEL_PATH is unset.

tests/test_roundtrip.py
  Full encode -> decode roundtrip asserting exact byte and SHA-256 match.
  Skips if MODEL_PATH is unset.
```

---

## 14. Code Style Rules

- Python 3.11+. Full type hints on every function and method.
- Google-style docstrings on every class and public function/method.
- No `print()` anywhere — use `rich.console.Console` only.
- Synchronous in-process `llama_cpp` calls (no async HTTP loops).
- Max line length: 100 chars.
- Constants imported from `lac.constants` — never magic numbers inline.
- `Path` objects for all file paths — never raw strings.

---

## Data Flow

```mermaid
flowchart LR
    A[Input text] --> B[Tokenizer: BPE]
    B --> C[Token stream]
    C --> D[TokenPredictor: llama_cpp]
    D --> E[probs_cdf: softmax + scale to SCALE]
    E --> F[ArithmeticEncoder]
    F --> G[Bitstream]
    G --> H[.lac file: header + payload]
```

---

## Encoder/Decoder Symmetry

This symmetry is why the original Ollama HTTP-based predictor failed — GPU
floating point was not bit-exact across separate calls, so encoder and decoder
derived different CDFs for identical context, corrupting the roundtrip.

```mermaid
sequenceDiagram
    participant Enc as Encoder
    participant Pred as TokenPredictor (CPU, n_gpu_layers=0)
    participant Dec as Decoder
    Enc->>Pred: reset()
    Enc->>Pred: probs_cdf() for token 1
    Pred-->>Enc: CDF (deterministic)
    Enc->>Pred: advance(token_1)
    Note over Enc,Dec: Encoder writes bits using CDF
    Dec->>Pred: reset() [separate call, same model state]
    Dec->>Pred: probs_cdf() for token 1
    Pred-->>Dec: CDF (MUST be bit-identical to encoder's)
    Dec->>Pred: advance(token_1)
    Note over Enc,Dec: Decoder reads bits using same CDF
```
