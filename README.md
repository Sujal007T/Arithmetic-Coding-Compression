# LAC — LLM Arithmetic Coder

Compress text using an in-process local GGUF language model (`llama-cpp-python`)
paired with 32-bit integer arithmetic coding. The LLM predicts next-token
probability distributions over byte-level BPE tokens, and the arithmetic coder
packs each token into a compact `LAC2` bitstream.

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the full module contracts, file
format, and data-flow diagrams, and [`RESULTS.md`](./RESULTS.md) for complete
benchmark data.

## Setup

1. Install the package and `llama-cpp-python`:

```bash
pip install -e ".[dev]"
pip install llama-cpp-python
```

2. Download a local GGUF base model (the tested setup uses the Q4_K_M
   quantization from `mradermacher/Qwen2.5-7B-GGUF` — the **base** model, not
   Instruct, because base models produce stronger next-token probabilities for
   raw document continuation). Place the `.gguf` file under `models/`.

3. Configure `.env`:

```bash
cp .env.example .env
```

Edit `.env` to point `MODEL_PATH` at your downloaded `.gguf` file and set
`THREADS` for your CPU:

```dotenv
MODEL_PATH=./models/Qwen2.5-7B.Q4_K_M.gguf
THREADS=8
```

## CLI Usage

```bash
# Compress a text file (writes <input>.lac by default)
lac encode chapter1.txt
lac encode chapter1.txt --output chapter1.lac --model-path ./models/Qwen2.5-7B.Q4_K_M.gguf

# Decompress and verify SHA-256 against the original
lac decode chapter1.lac --verify chapter1.txt

# Quick encode + decode roundtrip benchmark on the first N characters
lac benchmark chapter1.txt --chars 200
```

## Results

All numbers below are measured, not estimated — both LAC and gzip were run on
the exact same input files, and every roundtrip was verified byte-for-byte
correct via SHA-256. Model: Qwen2.5-7B (base, not instruct), Q4_K_M
quantization, run fully local and offline with CPU-forced inference
(`n_gpu_layers=0`).

| Sample | Size | LAC bpb | gzip -9 bpb | LAC vs gzip |
|---|---|---|---|---|
| Moby Dick, Ch.1 opening | 528 B | 1.199 | — *(estimated 2.5)* | ~2.09x |
| Moby Dick, Ch.1 (large) | 15,000 B | 0.815 | 3.807 (measured) | **4.67x** |
| Own unpublished writing | 2,175 B | 0.586 | 3.914 (measured) | **6.68x** |

Note: measured gzip -9 came in at 3.8–3.9 bpb on these samples, noticeably
worse than the ~2.5 bpb figure commonly cited (and still shown in the CLI's
own `benchmark` table as a quick estimate) — so LAC's real advantage is larger
than that built-in estimate suggests.

**Key finding:** compression improves with context length as the model's
predictions sharpen. **Key finding:** a short sample of original, unpublished
writing compressed *better* (0.586 bpb) than the public-domain Moby Dick text
(0.815 bpb) — a single data point, not a rigorous study, but it suggests the
gain comes from genuine language modeling rather than memorization of this
specific, heavily-trained-on text.

## Testing

The test suite covers:

- **Arithmetic coder correctness** — bit I/O roundtrips, uniform/skewed/
  single-symbol CDF encode-decode cycles (`test_arithmetic.py`)
- **Predictor CDF properties** — sum-to-SCALE, minimum counts, deterministic
  tie-breaking, reset-before-use enforcement (`test_predictor.py`)
- **End-to-end determinism** — identical CDFs across interleaved calls
  (`test_determinism.py`) and across different CPU thread counts
  (`test_determinism_threading.py`)
- **Full roundtrip** — encode → decode → exact byte and SHA-256 match
  (`test_roundtrip.py`)
- **Edge cases** — empty input, single byte, pure whitespace, repeated
  characters (`test_edge_cases.py`)
- **Chunk boundary correctness** — exact, one-over, and one-under
  `CHUNK_TOKENS` boundaries (`test_chunk_boundaries.py`)
- **Corrupted/truncated file handling** — truncated payloads, flipped bits,
  and bad magic bytes all raise clear `ValueError`s instead of raw
  `struct.error`/`IndexError` tracebacks (`test_corruption.py`)
- **Model-mismatch detection** — decoding with a different model than the
  one used to encode emits a clear warning (see Known Limitations below)
  (`test_model_mismatch.py`)
- **Compression regression guard** — fails if a future change pushes bits/byte
  on a fixed prose sample above a set threshold (`test_regression_bpb.py`)

Run the full suite with:

```bash
python3 -m pytest tests/ -v -s
```

Most tests requiring a real model automatically skip if `MODEL_PATH` is unset
or the GGUF file is missing.

## Known Limitations

- **CPU-only inference is mandatory.** `n_gpu_layers=0` is required for
  bit-exact determinism, because GPU/Metal floating-point reductions are not
  bit-identical across separate calls — even a 1-ULP shift desynchronizes the
  encoder and decoder CDFs and corrupts the stream. This means there is no
  path to GPU-accelerated speedup without reintroducing that risk.
- **Compressed files are not portable.** A `.lac` file is tightly coupled to
  the exact GGUF model file and `llama-cpp-python` version used to create it
  — unlike gzip or zip, it cannot be decoded with a different model or
  library build.
- **Model mismatch degrades silently, not safely.** If you decode with a
  different model than the one used to encode, the tool emits a warning but
  still attempts to decode — this will produce garbage output, not a hard
  failure. This is documented, intentional behavior, not a bug.
- **Encoding/decoding speed is slow** (roughly 5–20 tokens/sec on Apple
  Silicon CPU), making this a research/educational tool rather than a
  practical general-purpose compressor.
- **Benchmark text may be memorized.** Moby Dick is public domain and almost
  certainly present in Qwen2.5's training corpus, which could inflate its
  compression ratio. The comparison against original, unpublished writing
  (see Results) is a partial check on this, but not a substitute for testing
  on a larger, more varied corpus of genuinely unseen text.
- **Only tested on English prose.** Code, non-English text, and structured
  data formats were not evaluated.

## License

MIT — see [`LICENSE`](./LICENSE).
