# Bare-Metal C LLM Inference Engine

A single-binary, zero-dependency LLM runtime in plain C11. It runs GGUF models
directly from `cmd.exe` or `bash`, streams weights out of an `mmap` without ever
loading the file into RAM, and reaches the memory-bandwidth limit of the machine
it runs on.

Built for laptops that everyone says are too small: **4–8 GB of RAM, integrated
graphics or CPU only**.

```
$ ./infer_engine -m qwen2.5-coder-1.5b-instruct-q4_k_m.gguf

  bare-metal C LLM engine  |  Qwen2.5-Coder-1.5B  |  Q4_K 1.1 GB  |  4 threads  |  AVX2+FMA+F16C
  /help for commands, /exit to quit

user> write a haiku about pointers

assistant> Addresses in hand,
silent arrows through the heap—
free, then touch nothing.

 ---------------------------------------------------------------
 prompt 31 tok @ 84.2 tok/s   gen 24 tok @ 41.6 tok/s
 TTFT 368 ms   total 0.94 s   RSS 1043 MB   ctx 55/4096   AVX2+FMA+F16C x4
 ---------------------------------------------------------------
```

---

## Quick start

**Linux / macOS**

```bash
make                                   # -> build/infer_engine
./build/infer_engine -m model.gguf
```

**Windows**

```bat
build.bat
infer_engine.exe -m model.gguf
```

`build.bat` finds Visual Studio on its own (via `vswhere`) if you are not
already in a Developer Command Prompt. Nothing else is required — no CMake, no
OpenMP runtime, no BLAS, no CUDA, no Python at runtime.

Get a model with the bundled downloader, or drop in any GGUF you already have:

```bash
python download_model.py            # menu of the supported models
```

---

## What makes it fast

| | |
|---|---|
| **Zero-copy loading** | `mmap` / `MapViewOfFile`. Weights are read from page cache in place. Loading a 1.1 GB model takes ~20 ms and the process heap stays under 40 MB. |
| **Runtime ISA dispatch** | One binary contains scalar, AVX2, AVX-512+VNNI and NEON kernels; CPUID picks the best at startup. `--isa` forces one for A/B testing. |
| **Integer-pipeline kernels** | Activations are quantized to int8 once per matmul, then `_mm256_maddubs_epi16` / `_mm256_dpbusd_epi32` (VNNI) / `vdotq_s32` (NEON dotprod) do the work. One fp32 FMA per 32-element block. |
| **Batched prefill** | Prompt tokens go through a cache-blocked GEMM that reuses each weight row across the batch — up to **29.7×** faster than token-at-a-time. |
| **fp16 KV cache** | Halves cache RAM and is slightly faster than fp32, because attention reads half the bytes. |
| **Pinned thread pool** | Win32/pthreads with a spin-then-yield barrier and core affinity. Sub-microsecond dispatch, ~120 dispatches per token, no libgomp dependency. |
| **Multi-turn without recompute** | Turn *N* is appended to the KV cache; the transcript is never re-processed. |

Measured on a 2-thread, 3.9 GB VM (weaker than the target laptops):

| | scalar C | **this engine** |
|---|---|---|
| Qwen2.5-0.5B Q4_K_M decode | 5.97 tok/s | **35.4 tok/s** |
| Qwen2.5-0.5B Q4_K_M prefill | 11.0 tok/s | **72.8 tok/s** |

Full tables, profiler output and the before/after comparison: **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## Supported models

Any GGUF v2/v3 file with a `llama` or `qwen2`-family architecture, including all
of the models in `download_model.py`:

* Qwen2.5-Coder 7B / 1.5B / 0.5B (instruct)
* Qwen2.5-Coder-7B-Instruct-abliterated-v2
* DeepSeek-R1-Distill-Qwen-7B (+ abliterated)
* Dolphin 2.9.2 Qwen2 7B
* Llama 3.2 1B / 3B

**Quantizations** (all validated bit-exact against the reference `gguf`
implementation): `Q2_K` `Q3_K` `Q4_K` `Q5_K` `Q6_K` `Q4_0` `Q4_1` `Q5_0` `Q5_1`
`Q8_0` `IQ4_NL` `F16` `BF16` `F32`, in any mixture (a `Q4_K_M` file mixes Q4_K,
Q6_K and Q5_0 in one model — that is handled per tensor).

The chat template is detected from GGUF metadata: ChatML (Qwen), Llama-3 header
tokens, and Mistral `[INST]`. GQA, QKV biases, tied embeddings, NeoX and normal
RoPE, and `attention.key_length ≠ dim/n_heads` are all handled.

---

## Command line

```
infer_engine -m model.gguf [options] [-p "prompt"]

  -m <path>            GGUF model (mmap'ed, never fully loaded)
  -p <text>            one-shot prompt (omit for the interactive REPL)
  -s, --system <text>  system prompt
  -n <count>           max new tokens              (default 512)
  -t <threads>         worker threads              (default: physical cores)
  -c, --ctx <n>        context window              (default: model max)
      --temp <v>       temperature, 0 = greedy     (default 0.7)
      --top-p <v>      nucleus sampling            (default 0.9)
      --top-k <n>      top-k                       (default 40)
      --min-p <v>      min-p                       (default 0.05)
      --repeat-penalty <v> / --repeat-last-n <n>   (default 1.1 / 64)
      --seed <n>       RNG seed
      --raw            no chat template, pure completion
      --uncensored     zero-refusal system prompt
      --kv-f32         fp32 KV cache (default fp16, half the RAM)
      --isa <name>     force generic | avx2 | avx512 | neon
      --bench [pp tg]  throughput benchmark + phase profiler
      --bench-kernels  per-quantization kernel microbenchmark
      --json           newline-delimited JSON stream (for tools / the Web UI)
      --no-stats       hide the telemetry footer
      --no-color       disable ANSI colour
  -v, --verbose        print the model card on load
```

### REPL commands

```
/help                 command list
/stats                telemetry for the last turn
/temp <v>             temperature (0 = greedy)
/topp <v>  /topk <n>  nucleus / top-k
/minp <v>             min-p cutoff
/penalty <v>          repetition penalty
/n <count>            max new tokens
/system <text>        replace the system prompt
/uncensored           switch to the zero-refusal system prompt
/raw                  toggle raw completion mode
/clear                reset the conversation and the KV cache
/model                show the model card
/paste                multi-line input, end with a lone "."
/exit                 quit
```

Multi-line input also works by ending a line with `\`.

---

## Web UI

```bash
python server.py        # then open http://localhost:8080
```

`server.py` drives the same binary in `--json` mode and streams tokens over SSE
to `index.html`, with live tok/s, TTFT and RAM.

---

## Testing

```bash
pip install numpy gguf                     # test-data generators only
python tools/gen_kernel_vectors.py tests/kernel_vectors.bin
python tools/make_test_model.py tests/
make test
```

Two suites, both diffing against reference implementations rather than against
"looks reasonable":

1. **`tests/test_kernels.c`** — 112 golden vectors produced by the official
   `gguf` Python package. Every dequantizer must be **bit-exact**; every dot
   product is checked against float64; all ISA variants must agree.
2. **`tests/test_forward.c`** — a real GGUF model is generated, run through a
   NumPy implementation of Qwen2, and compared with the engine
   (fp32 cosine `1.000000`, max Δlogit `6e-7`). Also verifies that batched
   prefill equals token-by-token, that incremental KV continuation equals a
   single pass, and that the tokenizer round-trips code, ChatML and CJK text.

```
$ make test
=== 1/2  kernel golden vectors (vs the official gguf reference) ===
ALL TESTS PASSED: 0 failures across 3 ISA variant(s)
=== 2/2  end-to-end forward pass (vs a NumPy reference model) ===
ALL TESTS PASSED (0 failures)
```

Benchmarks without a multi-gigabyte download — synthesise a file with the exact
geometry of a real model:

```bash
python tools/make_bench_model.py qwen2.5-7b q4_0 ~/models/q7b.gguf
./build/infer_engine -m ~/models/q7b.gguf --bench 128 64
```

---

## Source layout

```
platform.h          mmap, aligned alloc, timers, RSS, CPUID, console setup
gguf_types.h        GGUF enums, packed block layouts, fp16/bf16 conversion
kernels.h           kernel table + runtime dispatch API
kernels_impl.h      all kernels; compiled once per ISA level
kernels_{generic,avx2,avx512,neon}.c   4-line wrappers around kernels_impl.h
kernels.c           CPUID-based dispatcher
threadpool.h        pinned spin-barrier worker pool (Win32 / pthreads)
infer_engine.h/.c   GGUF reader, BPE+SPM tokenizer, sampler, forward pass
main.c              CLI, REPL, benchmarks, JSON streaming
tests/              golden-vector and end-to-end suites
tools/              test-data / benchmark-model generators (Python, dev only)
infer_engine_cuda.cu   optional CUDA GEMV kernels (`make cuda`, not yet wired in)
```

## Requirements

* A C11 compiler: GCC, Clang, or MSVC 2019+
* Nothing else. The binary links only libc, libm and pthreads.

## Known limitations

* The ARM64 NEON path compiles but could not be executed in the development
  environment (no ARM hardware or cross-toolchain available) — treat it as
  untested on silicon.
* `infer_engine_cuda.cu` is standalone; GPU offload is not wired into the
  forward pass yet. Everything above is CPU-only.
* Mixture-of-experts and vision architectures are not supported.
