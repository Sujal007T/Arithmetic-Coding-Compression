# LAC — LLM Arithmetic Coder

Compress text using an in-process local GGUF language model (`llama-cpp-python`)
paired with 32-bit integer arithmetic coding. The LLM predicts next-token
probability distributions over byte-level BPE tokens, and the arithmetic coder
packs each token into a compact `LAC2` bitstream.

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

Measured on *Moby Dick* Chapter 1 excerpts using `Qwen2.5-7B.Q4_K_M.gguf` on CPU
(`n_gpu_layers=0`, `CHUNK_TOKENS=500`), compared against a ~2.5 bits/byte gzip
baseline:

| Input Size | Bits per Byte | vs gzip (2.5 bpb) | Notes |
|---:|---:|---:|---|
| 204 bytes | 5.447 bpb | 0.46x | Chapter heading; high entropy / worse than gzip |
| 528 bytes | 1.199 bpb | 2.09x better | Short prose excerpt |
| 5,000 bytes | 0.660 bpb | 3.79x better | Full chapter excerpt |

## Known Limitations

CPU-only inference (`n_gpu_layers=0`) is mandatory for bit-exact determinism
because GPU/Metal floating-point reductions are not bit-identical across
separate calls, so GPU acceleration cannot be used without desynchronizing
encoder and decoder CDFs. Compressed `.lac` files are tightly coupled to the
exact GGUF model file and `llama-cpp-python` version used to create them and
are not portable across different models or library builds. In addition, the
benchmark text (*Moby Dick*) is almost certainly present in Qwen2.5's training
corpus, so the measured compression ratios may not generalize to unseen or novel
text.
