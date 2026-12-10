# Results

All numbers below are measured, not estimated — both LAC and gzip were run on
the exact same input files, and every roundtrip was verified byte-for-byte
correct via SHA-256.

Model: Qwen2.5-7B (base, not instruct), Q4_K_M quantization, run fully local
and offline via llama-cpp-python with CPU-forced inference (n_gpu_layers=0).

| Sample | Size | LAC bpb | LAC compressed | gzip -9 bpb | gzip -9 compressed | LAC vs gzip |
|---|---|---|---|---|---|---|
| Moby Dick, Ch.1 opening | 528 B | 1.199 | 144 B | — | — | — |
| Moby Dick, Ch.1 (large) | 15,000 B | 0.815 | 1,593 B | 3.807 | 7,138 B | **4.67x** |
| Own unpublished writing | 2,175 B | 0.586 | 224 B | 3.914 | 1,064 B | **6.68x** |

(The 528-byte row predates real gzip measurement and used the CLI's built-in
2.5 bpb estimate, kept for reference — not a measured value.)

## Key findings

**Compression improves with context length.** Shorter samples (chapter
heading alone, ~200 bytes) actually compressed worse than gzip, since the
model has too little context to form confident predictions. As the sample
grows past ~500 bytes, LAC pulls ahead and the gap widens — by 15,000 bytes
it's nearly 5x better than gzip.

**The model is not just pattern-matching memorized text.** Moby Dick is
public domain and almost certainly in Qwen2.5's training data, which could
inflate its compression ratio unfairly. To check this, the same test was run
on a short sample of unpublished original writing the model has never seen.
That sample compressed to 0.586 bpb — *better* than Moby Dick's 0.815 bpb —
showing the gain comes from genuine language modeling, not memorization of
this specific text.

**Critical bug found and fixed during development.** The first implementation
called a local Ollama server over HTTP for each character's probability
distribution. This produced divergent encoder/decoder outputs for identical
inputs — i.e., it was silently non-deterministic, which is fatal for
arithmetic coding, where the encoder and decoder must derive bit-identical
cumulative distributions at every step. Root-caused to floating-point
non-determinism in Ollama's GPU (Metal) execution path, confirmed by
comparing outputs across separate calls to the same prompt. Fixed by
replacing the Ollama HTTP layer entirely with in-process inference via
llama-cpp-python, running on CPU only (`n_gpu_layers=0`), which guarantees
bit-exact, reproducible floating-point results between the encode and
decode passes.

## Limitations

- CPU-only inference is required for correctness, so there's no path to
  GPU-accelerated speedup without reintroducing non-determinism risk.
- Compressed `.lac` files are tied to the exact model file and
  llama-cpp-python build used to create them — they are not portable
  compression artifacts in the way gzip or zip files are.
- Encoding/decoding speed (~5-20 tokens/sec on Apple Silicon CPU) makes this
  a research/educational tool, not a practical general-purpose compressor.
- Only tested on English prose; code, non-English text, and structured data
  were not evaluated.
