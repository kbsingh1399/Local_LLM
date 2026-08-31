#!/usr/bin/env python3
"""
Create GGUF files with the exact geometry of the real target models
(Qwen2.5 0.5B/1.5B/7B, Llama-3.2 1B/3B) for honest performance benchmarking
without downloading gigabytes of weights.

Tensor payloads are tiled from a single correctly-formed quantization block
(sane fp16 scales, pseudo-random quants), so the memory traffic, block layout
and arithmetic are byte-for-byte identical to a real checkpoint - only the
numbers are meaningless.  Timing is data independent, so tok/s measured here
is what the same machine gets on the real model.

Usage: python tools/make_bench_model.py qwen2.5-0.5b q4_k out.gguf
"""
import os
import sys

import numpy as np
from gguf import GGUFWriter, GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as T

PRESETS = {
    # name              arch     dim  hidden  L   H  KVH  hd   vocab   ctx    bias
    "qwen2.5-0.5b":  ("qwen2",   896,  4864, 24, 14,  2,  64, 151936, 32768, True),
    "qwen2.5-1.5b":  ("qwen2",  1536,  8960, 28, 12,  2, 128, 151936, 32768, True),
    "qwen2.5-3b":    ("qwen2",  2048, 11008, 36, 16,  2, 128, 151936, 32768, True),
    "qwen2.5-7b":    ("qwen2",  3584, 18944, 28, 28,  4, 128, 152064, 32768, True),
    "llama3.2-1b":   ("llama",  2048,  8192, 16, 32,  8,  64, 128256, 8192,  False),
    "llama3.2-3b":   ("llama",  3072,  8192, 28, 24,  8, 128, 128256, 8192,  False),
}

QUANTS = {
    "q4_0": T.Q4_0, "q4_1": T.Q4_1, "q5_0": T.Q5_0, "q5_1": T.Q5_1,
    "q8_0": T.Q8_0, "q2_k": T.Q2_K, "q3_k": T.Q3_K, "q4_k": T.Q4_K,
    "q5_k": T.Q5_K, "q6_k": T.Q6_K, "f16": T.F16,
}

# byte offsets of the fp16 scale fields, so the tiled block decodes sanely
FP16_FIELDS = {
    T.Q4_0: [0], T.Q4_1: [0, 2], T.Q5_0: [0], T.Q5_1: [0, 2], T.Q8_0: [0],
    T.Q2_K: [80, 82], T.Q3_K: [108], T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208],
}


def make_block(t, rng):
    blk, tsize = GGML_QUANT_SIZES[t]
    if t == T.F16:
        return np.float16(rng.standard_normal(64) * 0.05).tobytes(), 64 * 2, 64
    b = bytearray(rng.integers(0, 256, size=tsize, dtype=np.uint8).tobytes())
    for off in FP16_FIELDS.get(t, []):
        d = np.float16(0.02 + rng.random() * 0.01)
        b[off:off + 2] = d.tobytes()
    return bytes(b), tsize, blk


def fallback(t, cols):
    """llama.cpp falls back to a 32-block type when a row is not a multiple of
    256, which is exactly what happens to attn_q/attn_output of Qwen2.5-0.5B."""
    blk, _ = GGML_QUANT_SIZES[t]
    if blk == 256 and cols % 256 != 0:
        return T.Q5_0 if t in (T.Q5_K, T.Q6_K) else T.Q4_0
    return t


def tiled(t, rows, cols, rng):
    """rows x cols logical elements as quantized bytes, tiled from one block."""
    if t == T.F16:
        pat = np.float16(rng.standard_normal(cols) * 0.05)
        return np.tile(pat.view(np.uint8), (rows, 1))
    blk, tsize = GGML_QUANT_SIZES[t]
    if cols % blk:
        raise ValueError(f"{cols} not divisible by block {blk}")
    one, _, _ = make_block(t, rng)
    row = np.frombuffer(one * (cols // blk), dtype=np.uint8)
    return np.tile(row, (rows, 1))


def main(preset, quant, out):
    arch, dim, hidden, L, H, KVH, hd, vocab, ctx, bias = PRESETS[preset]
    t = QUANTS[quant]
    rng = np.random.default_rng(7)

    wr = GGUFWriter(out, arch)
    wr.add_name(f"bench-{preset}")
    wr.add_context_length(ctx)
    wr.add_embedding_length(dim)
    wr.add_block_count(L)
    wr.add_feed_forward_length(hidden)
    wr.add_head_count(H)
    wr.add_head_count_kv(KVH)
    wr.add_key_length(hd)
    wr.add_value_length(hd)
    wr.add_layer_norm_rms_eps(1e-6)
    wr.add_rope_freq_base(1000000.0 if arch == "qwen2" else 500000.0)
    wr.add_rope_dimension_count(hd)
    wr.add_file_type(1)

    # compact placeholder tokenizer (correct size, tiny strings)
    toks = [f"t{i}" for i in range(vocab)]
    toks[0] = "<|endoftext|>"
    toks[1] = "<|im_start|>"
    toks[2] = "<|im_end|>"
    types = [1] * vocab
    types[0] = types[1] = types[2] = 3
    wr.add_tokenizer_model("gpt2")
    wr.add_token_list(toks)
    wr.add_token_types(types)
    wr.add_token_merges([])
    wr.add_bos_token_id(0)
    wr.add_eos_token_id(2)

    # Two-pass writing: declare every tensor first, then stream the payloads one
    # at a time.  A 7B model is 4+ GB - buffering it in RAM would OOM exactly the
    # kind of machine this engine targets.
    specs = []

    def add(name, rows, cols, ttype):
        ttype = fallback(ttype, cols)
        blk, tsize = GGML_QUANT_SIZES[ttype]
        nbytes = rows * (cols // blk) * tsize
        wr.add_tensor_info(name, [rows, cols], np.dtype(np.float32), nbytes, raw_dtype=ttype)
        specs.append((name, rows, cols, ttype, False))

    def add_f32(name, n):
        wr.add_tensor_info(name, [n], np.dtype(np.float32), n * 4, raw_dtype=T.F32)
        specs.append((name, n, 0, T.F32, True))

    # llama.cpp's *_K_M mixes: V and the FFN down-projection get one more bit,
    # the output head gets Q6_K.  Reproduce that so the benchmark is honest.
    mixes = {T.Q4_K: (T.Q6_K, T.Q6_K), T.Q3_K: (T.Q5_K, T.Q4_K), T.Q5_K: (T.Q6_K, T.Q6_K)}
    t_v, t_down = mixes.get(t, (t, t))
    t_out = T.Q6_K if t in mixes else t

    add("token_embd.weight", vocab, dim, t)
    for l in range(L):
        p = f"blk.{l}."
        add_f32(p + "attn_norm.weight", dim)
        add(p + "attn_q.weight", H * hd, dim, t)
        add(p + "attn_k.weight", KVH * hd, dim, t)
        add(p + "attn_v.weight", KVH * hd, dim, t_v)
        add(p + "attn_output.weight", dim, H * hd, t)
        if bias:
            add_f32(p + "attn_q.bias", H * hd)
            add_f32(p + "attn_k.bias", KVH * hd)
            add_f32(p + "attn_v.bias", KVH * hd)
        add_f32(p + "ffn_norm.weight", dim)
        add(p + "ffn_gate.weight", hidden, dim, t)
        add(p + "ffn_up.weight", hidden, dim, t)
        add(p + "ffn_down.weight", dim, hidden, t_down)
    add_f32("output_norm.weight", dim)
    add("output.weight", vocab, dim, t_out)

    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_ti_data_to_file()
    for name, rows, cols, ttype, is_1d in specs:
        if is_1d:
            data = np.ones(rows, dtype=np.float32) + \
                   rng.standard_normal(rows).astype(np.float32) * 0.02
        else:
            data = tiled(ttype, rows, cols, rng)
        wr.write_tensor_data(data)
    wr.close()
    print(f"{out}: {os.path.getsize(out)/2**30:.2f} GiB  "
          f"({preset}, {quant.upper()}, dim {dim}, {L} layers, vocab {vocab})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
