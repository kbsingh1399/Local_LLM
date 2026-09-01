# BENCHMARKS

All numbers below were measured on the machine this engine was developed on — a
deliberately weak "potato" target that is *slower* than the 4–8 GB laptops the
project aims at:

```
CPU     Intel Xeon @ 2.60 GHz (KVM), 1 physical core / 2 threads
        AVX2 + FMA + F16C, AVX-512F/BW/VL + AVX512-VNNI
RAM     3.9 GB total, measured stream read bandwidth 9.9 GB/s (single thread)
Cache   L1d 48 KB, L2 1.3 MB, L3 54 MB (shared, virtualised)
OS      Debian 12, gcc 12.2.0
```

Reproduce everything with:

```bash
make && make test
python tools/make_bench_model.py qwen2.5-1.5b q4_k ~/models/q15.gguf
./build/infer_engine --bench-kernels
./build/infer_engine -m ~/models/q15.gguf --bench 128 64
```

---

## 1. Kernel throughput (single core, 4096-wide dot products)

`GB/s` = quantized **weight bytes consumed per second**. This is the number that
determines token generation speed, because decoding a token streams every weight
in the model exactly once.

| type | scalar C | AVX2 | AVX-512+VNNI | speedup |
|---|---|---|---|---|
| Q4_0 | 1.14 | 7.74 | **8.65** | 7.6× |
| Q4_1 | 1.17 | 7.52 | **7.82** | 6.7× |
| Q5_0 | 0.67 | 7.41 | **7.92** | 11.9× |
| Q5_1 | 1.01 | 7.27 | **7.99** | 7.9× |
| Q8_0 | 4.59 | 20.27 | **22.84** | 5.0× |
| Q2_K | 0.56 | 5.80 | **5.79** | 10.4× |
| Q3_K | 0.94 | 5.26 | **6.07** | 6.4× |
| Q4_K | 2.78 | 10.57 | **11.27** | 4.1× |
| Q5_K | 2.78 | 9.42 | **10.56** | 3.8× |
| Q6_K | 2.14 | 11.22 | **13.32** | 6.2× |
| IQ4_NL | 1.15 | 7.71 | **8.57** | 7.5× |
| F16 | 1.30 | 26.90 | **26.94** | 20.7× |
| BF16 | 1.67 | 25.82 | **26.28** | 15.8× |

Vectorizing the Q2_K minimum-correction term (a 16-iteration scalar loop that
cost as much as the kernel itself) took it from 3.25 to 5.80 GB/s. Q4_K and Q6_K
(the two formats in a `Q4_K_M` file) exceed this machine's
**9.9 GB/s** memory bandwidth on a single core, i.e. the kernels are no longer
the bottleneck — RAM is. That is the goal.

## 2. End-to-end effect of SIMD

Qwen2.5-0.5B Q4_K_M, 2 threads, identical binary, `--isa` forcing each path:

| ISA path | prefill tok/s | decode tok/s |
|---|---|---|
| `--isa generic` (portable C) | 10.92 | 5.93 |
| `--isa avx2` | 66.56 | 32.58 |
| `--isa avx512` | **70.71** | **34.36** |

**5.9× faster decoding, 6.6× faster prompt processing** from the SIMD kernels
alone. The same binary picks the best path at runtime via CPUID.

## 3. Model sweep

2 threads, fp16 KV cache, 1024-token context, 64-token prompt:

| model | file size | prefill tok/s | decode tok/s | TTFT (64 tok) | RSS |
|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4_0 | 341 MB | 67.7 | **39.0** | 945 ms | 298 MB |
| Qwen2.5-0.5B Q4_K_M | 384 MB | 69.5 | **33.6** | 922 ms | 340 MB |
| Qwen2.5-0.5B Q8_0 | 642 MB | 75.6 | **26.3** | 847 ms | 533 MB |
| Llama-3.2-1B Q4_K_M | 942 MB | 32.7 | **15.9** | 1959 ms | 852 MB |
| Qwen2.5-1.5B Q4_K_M | 1.1 GB | 25.4 | **13.7** | 2522 ms | 1035 MB |

RSS never exceeds the model size: weights are read straight out of the mmap and
are evictable page cache, not heap. A real laptop (4–8 cores, 25–50 GB/s RAM)
sees roughly 3–6× these decode numbers because decoding scales with memory
bandwidth.

## 4. Where the time goes (`--bench` prints this automatically)

Qwen2.5-0.5B Q4_K_M decode, per token:

| phase | ms/token | share | GB/s |
|---|---|---|---|
| FFN gate/up | 11.89 | 38.3% | 9.89 |
| LM head (152k vocab) | 8.80 | 28.4% | 10.63 |
| FFN down | 6.51 | 21.0% | 13.19 |
| attention Q/K/V | 1.62 | 5.2% | 8.83 |
| attention output proj | 1.13 | 3.7% | 9.56 |
| attention (scores+values) | 0.25 | 0.8% | 5.07 |
| activation quantization | 0.83 | 2.7% | — |
| **total** | **31.3** | | **10.34 GB/s effective** |

10.34 GB/s against a measured hardware ceiling of 9.9 GB/s single-thread:
**decoding is running at the memory bandwidth limit of the machine**. No further
kernel optimization can help; only a smaller quantization can.

This profiler is what found the biggest win of the project. The first working
version spent **77% of every token in the LM head at 1.21 GB/s**, because
Qwen2.5-0.5B's 896-wide rows are not divisible by 256, so llama.cpp-compatible
quantizers fall back to Q5_0 for the output tensor — and Q5_0 was one of the
kernels still running scalar code. Vectorizing it took decoding from
**10.2 → 36.7 tok/s (3.6×)** with no other change.

## 5. Batched prefill (GEMM) vs token-by-token (GEMV)

Prompt processing reuses each weight row across the whole batch, so it is
compute-bound instead of bandwidth-bound:

| model | 1 tok at a time | batched (64) | speedup |
|---|---|---|---|
| tiny test model (dim 256) | 10.15 tok/s | 56.52 tok/s | **5.6×** |
| Qwen2.5-0.5B Q4_K_M | 32.3 tok/s | 66.9 tok/s | 2.1× |
| Qwen2.5-7B Q4_0 (RAM-starved) | 0.06 tok/s | 1.76 tok/s | **29.7×** |

The speedup is small on the 0.5B case only because this box has **two hyper-
threads on one physical core** — batching converts a bandwidth problem into a
compute problem, and there is almost no spare compute here. Measured prefill
runs at ~92% of this CPU's theoretical int8 throughput. On a 4–8 core laptop the
same code gives 5–10×. The RAM-starved 7B case shows the other extreme:
batching amortizes 4 GB of disk streaming over 64 tokens.

## 6. Thread scaling

Qwen2.5-1.5B Q4_K_M:

| threads | prefill tok/s | decode tok/s |
|---|---|---|
| 1 | 12.5 | 6.6 |
| 2 | 20.4 | **12.8** |

1.94× on 2 hyperthreads of a single core — near-linear, because the spin-barrier
thread pool costs well under a microsecond per dispatch (there are ~120
dispatches per token) and workers are pinned to cores.

## 7. Memory: fp16 vs fp32 KV cache

Qwen2.5-1.5B, 4096-token context:

| KV dtype | cache size | decode tok/s |
|---|---|---|
| fp16 (default) | 112 MB | 12.4 |
| fp32 (`--kv-f32`) | 224 MB | 12.0 |

Half the RAM and slightly *faster*, because attention reads half as many bytes.

## 8. Running a 7B model on a 3.9 GB machine

`qwen2.5-7b-q4_0.gguf` is **3.99 GiB** on a box with **3.9 GB of RAM**:

```
RSS 3743.7 MB for a 3.99 GB model file (mmap, 91.6% resident)
prompt eval (batched) 1.76 tok/s     token generation 0.05 tok/s
weight traffic 3794 MB/token -> 0.27 GB/s effective
```

It **runs and does not OOM** — the kernel evicts cold pages instead of the
process dying, which is the entire point of the mmap design. But it is
disk-bound: every token streams ~3.8 GB. This is the honest answer to "can I run
7B on a 4 GB laptop": yes, at about 1 token per 20 seconds. Use 1.5B-3B instead.

### Recommended model for each machine

| RAM | recommended | expected decode (4-core laptop) |
|---|---|---|
| 4 GB | Qwen2.5-0.5B/1.5B Q4_K_M, Llama-3.2-1B Q4_K_M | 15–60 tok/s |
| 6 GB | Qwen2.5-3B Q4_K_M | 8–15 tok/s |
| 8 GB | Qwen2.5-Coder-7B Q4_K_M (4.4 GB) | 4–8 tok/s |
| 16 GB | 7B Q6_K / Q8_0 | 3–6 tok/s |

Rule of thumb: **decode tok/s ≈ (your RAM bandwidth in GB/s) ÷ (model file size
in GB)**. Keep the file comfortably below total RAM.

## 9. Correctness, not just speed

Speed means nothing if the output is wrong. Two test suites gate every change:

**`tests/test_kernels.c`** — 112 golden vectors generated by the *official*
`gguf` Python package (`tools/gen_kernel_vectors.py`). Every dequantizer is
compared bit-for-bit and every dot product against a float64 reference:

```
type      rows  dequant maxerr    dot err (rel L1)  verdict
F32          8  0 (BIT-EXACT)     8.95e-09          PASS
F16          8  0 (BIT-EXACT)     8.53e-08          PASS
Q4_0         8  0 (BIT-EXACT)     0.000412          PASS
...  (14 types x 8 rows x 3 ISA variants)
Cross-ISA agreement (generic vs SIMD): max delta 0.000152 of L1 -> MATCH
ALL TESTS PASSED: 0 failures across 3 ISA variant(s)
```

**`tests/test_forward.c`** — a complete Qwen2 model is built by
`tools/make_test_model.py`, run through a NumPy reference implementation, and
compared against the C engine:

```
model   cosine       max |dlogit|   argmax    batch==1x1   verdict
f32     1.000000     5.96e-07       match     identical    PASS
q8_0    0.999912     0.0151         match     identical    PASS
q4_0    0.999909     0.0132         match     identical    PASS
q4_k    0.999875     0.0141         match     identical    PASS
q6_k    0.999898     0.0157         match     identical    PASS

incremental KV (10 + 20 tokens) vs single 30-token pass: cosine 1.000000  PASS
tokenizer round trip: 4/4 PASS (code, ChatML, CJK, accents)
```

Each quantization is compared against a NumPy run using *the same* weights
dequantized by the official reference, so the tolerance is tight (any real bug —
wrong RoPE style, GQA mapping, cache index — collapses the cosine to ~0.3).

## 10. Comparison with the previous version of this repository

The engine that was in this repo before could not produce correct output. Both
versions were built and run on the same machine and the same model file
(the old one needed a POSIX shim, since it was Windows-only):

| | before | after |
|---|---|---|
| runs on Linux/macOS | ❌ (hard `#include <windows.h>`) | ✅ |
| correct output | ❌ emits token 151935 forever | ✅ validated vs NumPy |
| tensor lookup | `strstr` — resolved the LM head to `blk.0.attn_output.weight` | exact-match hash table |
| Q4_K dequantization | wrong sub-block scale unpacking | bit-exact vs reference |
| Q6_K / Q5_K / Q3_K / Q2_K / Q5_0 / Q5_1 | `vec_dot` returned `0.0f` | all implemented + SIMD |
| RoPE | NORM only → Qwen2/Llama-3 garbage | NORM + NeoX, auto-selected |
| BPE tokenizer | keyed on `scores` (absent in BPE models) | rank-ordered `merges`, byte-level codec |
| GGUF metadata | unbounded parsing, trusted offsets | fully bounds-checked |
| head_dim | `dim / n_heads` | honours `attention.key_length` |
| prompt processing | one token at a time | batched GEMM (up to 29.7× here) |
| KV cache | fp32 only | fp16 default (½ the RAM) |
| multi-turn chat | recomputed the whole transcript | appends to the KV cache |
| threading | OpenMP (runtime DLL) | built-in pinned pool, zero deps |
| ISA selection | compile-time `-mavx2` | runtime CPUID: generic/AVX2/AVX-512/NEON |
| tests | none | 112 golden vectors + end-to-end NumPy diff |

The old build reports "49.56 tok/s" on Qwen2.5-0.5B Q4_0, but that number is
meaningless: it touches only 91 MB of the 341 MB model because most of its
tensor bindings are wrong, and it never evaluates the real 152k-row LM head.
The new engine does ~5× more arithmetic per token *and* produces correct text.
