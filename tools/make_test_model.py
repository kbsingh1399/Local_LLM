#!/usr/bin/env python3
"""
Build a *real* GGUF model (Qwen2 architecture, byte-level BPE tokenizer) plus a
NumPy reference forward pass, so the C engine can be validated end to end
without downloading a 5 GB checkpoint.

Outputs (into tests/):
  tiny-<quant>.gguf     model files in several quantizations
  ref_logits.bin        tokens + reference fp32 logits from the NumPy model

The Q4_K / Q6_K quantizers below are round-trip verified against the official
gguf.quants.dequantize() reference before being written.

Usage: python tools/make_test_model.py tests/
"""
import os
import struct
import sys

import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType
from gguf import quants

# ---------------------------------------------------------------------------
# Model hyper-parameters (small enough to run instantly, big enough to be real)
# ---------------------------------------------------------------------------
DIM, HIDDEN, LAYERS = 256, 704, 4
HEADS, KV_HEADS = 8, 2
HEAD_DIM = DIM // HEADS
CTX = 512
ROPE_BASE = 1000000.0
EPS = 1e-6

rng = np.random.default_rng(20240531)


# ---------------------------------------------------------------------------
# K-quant quantizers (ggml-compatible bit layouts)
# ---------------------------------------------------------------------------
def quantize_q4_K(x: np.ndarray) -> np.ndarray:
    rows, n = x.shape
    assert n % 256 == 0
    out = bytearray()
    for r in range(rows):
        for sb in range(n // 256):
            v = x[r, sb * 256:(sb + 1) * 256].astype(np.float64).reshape(8, 32)
            mins = np.maximum(-v.min(axis=1), 0.0)
            scales = (v.max(axis=1) + mins) / 15.0
            scales = np.maximum(scales, 1e-30)
            d = scales.max() / 63.0
            dmin = mins.max() / 63.0
            d = max(d, 1e-30)
            dmin = max(dmin, 1e-30)
            ls = np.clip(np.rint(scales / d), 0, 63).astype(np.int64)
            lm = np.clip(np.rint(mins / dmin), 0, 63).astype(np.int64)
            d16 = np.float16(d)
            dmin16 = np.float16(dmin)
            step = (np.float32(d16) * ls).reshape(8, 1)
            off = (np.float32(dmin16) * lm).reshape(8, 1)
            q = np.clip(np.rint((v + off) / np.where(step == 0, 1, step)), 0, 15).astype(np.uint8)

            sc_bytes = bytearray(12)
            for j in range(4):
                sc_bytes[j] = int(ls[j] & 63) | ((int(ls[j + 4]) >> 4 & 3) << 6)
                sc_bytes[j + 4] = int(lm[j] & 63) | ((int(lm[j + 4]) >> 4 & 3) << 6)
                sc_bytes[j + 8] = (int(ls[j + 4]) & 0xF) | ((int(lm[j + 4]) & 0xF) << 4)
            qs = bytearray(128)
            for j in range(4):
                lo = q[2 * j]
                hi = q[2 * j + 1]
                for l in range(32):
                    qs[32 * j + l] = int(lo[l]) | (int(hi[l]) << 4)
            out += d16.tobytes() + dmin16.tobytes() + bytes(sc_bytes) + bytes(qs)
    return np.frombuffer(bytes(out), dtype=np.uint8).reshape(rows, -1)


def quantize_q6_K(x: np.ndarray) -> np.ndarray:
    rows, n = x.shape
    assert n % 256 == 0
    out = bytearray()
    for r in range(rows):
        for sb in range(n // 256):
            v = x[r, sb * 256:(sb + 1) * 256].astype(np.float64).reshape(16, 16)
            s = np.abs(v).max(axis=1) / 32.0
            s = np.maximum(s, 1e-30)
            d = s.max() / 127.0
            d16 = np.float16(max(d, 1e-30))
            sc = np.clip(np.rint(s / np.float32(d16)), -127, 127).astype(np.int64)
            step = (np.float32(d16) * sc).reshape(16, 1)
            q = np.clip(np.rint(v / np.where(step == 0, 1, step)), -32, 31).astype(np.int64) + 32

            ql = bytearray(128)
            qh = bytearray(64)
            qflat = q.reshape(256)
            for chunk in range(2):
                base = chunk * 128
                for l in range(32):
                    v0 = int(qflat[base + l])
                    v1 = int(qflat[base + 32 + l])
                    v2 = int(qflat[base + 64 + l])
                    v3 = int(qflat[base + 96 + l])
                    ql[chunk * 64 + l] = (v0 & 0xF) | ((v2 & 0xF) << 4)
                    ql[chunk * 64 + 32 + l] = (v1 & 0xF) | ((v3 & 0xF) << 4)
                    qh[chunk * 32 + l] = ((v0 >> 4) & 3) | (((v1 >> 4) & 3) << 2) | \
                                         (((v2 >> 4) & 3) << 4) | (((v3 >> 4) & 3) << 6)
            out += bytes(ql) + bytes(qh) + sc.astype(np.int8).tobytes() + d16.tobytes()
    return np.frombuffer(bytes(out), dtype=np.uint8).reshape(rows, -1)


CUSTOM_QUANT = {
    GGMLQuantizationType.Q4_K: quantize_q4_K,
    GGMLQuantizationType.Q6_K: quantize_q6_K,
}


def quantize(x: np.ndarray, t) -> np.ndarray:
    if t in CUSTOM_QUANT:
        q = CUSTOM_QUANT[t](x)
        # round-trip check against the official reference dequantizer
        back = quants.dequantize(q, t)
        err = np.abs(back - x).max() / (np.abs(x).max() + 1e-9)
        assert err < 0.15, f"{t.name} round trip error too large: {err}"
        return q
    return quants.quantize(x, t)


# ---------------------------------------------------------------------------
# Tokenizer: byte-level BPE with a handful of real merges + ChatML specials
# ---------------------------------------------------------------------------
def byte_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = byte_to_unicode()


def build_tokenizer():
    tokens, types = [], []
    for b in range(256):
        tokens.append(B2U[b])
        types.append(1)

    merges = []
    corpus = ("the quick brown fox jumps over the lazy dog def main return import class "
              "for while if else print hello world python engine inference tokens speed "
              "of and to in is it you that he was for on are as with his they be at one "
              "have this from or had by hot but some what there we can out other were all")
    # learn a few hundred merges GPT-2 style
    words = [" " + w if i else w for i, w in enumerate(corpus.split(" "))]
    vocab_words = {}
    for w in words:
        sym = tuple(B2U[b] for b in w.encode())
        vocab_words[sym] = vocab_words.get(sym, 0) + 1

    for _ in range(400):
        pairs = {}
        for sym, freq in vocab_words.items():
            for i in range(len(sym) - 1):
                pairs[(sym[i], sym[i + 1])] = pairs.get((sym[i], sym[i + 1]), 0) + freq
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))
        if pairs[best] < 1:
            break
        merges.append(f"{best[0]} {best[1]}")
        merged = best[0] + best[1]
        if merged not in tokens:
            tokens.append(merged)
            types.append(1)
        new_vocab = {}
        for sym, freq in vocab_words.items():
            out, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                    out.append(merged)
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            new_vocab[tuple(out)] = freq
        vocab_words = new_vocab

    for sp in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        tokens.append(sp)
        types.append(3)

    # pad to a multiple of 32 so every tensor row is block-aligned
    i = 0
    while len(tokens) % 32:
        cand = f"<|unused{i}|>"
        i += 1
        tokens.append(cand)
        types.append(5)
    return tokens, types, merges


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def make_weights(vocab):
    def r(*shape, s=0.02):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    w = {
        "token_embd.weight": r(vocab, DIM),
        "output_norm.weight": (1.0 + rng.standard_normal(DIM) * 0.02).astype(np.float32),
        "output.weight": r(vocab, DIM),
    }
    for l in range(LAYERS):
        p = f"blk.{l}."
        w[p + "attn_norm.weight"] = (1.0 + rng.standard_normal(DIM) * 0.02).astype(np.float32)
        w[p + "attn_q.weight"] = r(HEADS * HEAD_DIM, DIM)
        w[p + "attn_k.weight"] = r(KV_HEADS * HEAD_DIM, DIM)
        w[p + "attn_v.weight"] = r(KV_HEADS * HEAD_DIM, DIM)
        w[p + "attn_q.bias"] = r(HEADS * HEAD_DIM, s=0.01)
        w[p + "attn_k.bias"] = r(KV_HEADS * HEAD_DIM, s=0.01)
        w[p + "attn_v.bias"] = r(KV_HEADS * HEAD_DIM, s=0.01)
        w[p + "attn_output.weight"] = r(DIM, HEADS * HEAD_DIM)
        w[p + "ffn_norm.weight"] = (1.0 + rng.standard_normal(DIM) * 0.02).astype(np.float32)
        w[p + "ffn_gate.weight"] = r(HIDDEN, DIM)
        w[p + "ffn_up.weight"] = r(HIDDEN, DIM)
        w[p + "ffn_down.weight"] = r(DIM, HIDDEN)
    return w


# ---------------------------------------------------------------------------
# NumPy reference forward pass (Qwen2: NeoX rope, GQA, SwiGLU, RMSNorm)
# ---------------------------------------------------------------------------
def rmsnorm(x, w):
    return x / np.sqrt((x * x).mean() + EPS) * w


def reference_forward(w, tokens):
    T = len(tokens)
    x = w["token_embd.weight"][tokens].astype(np.float32)     # [T, DIM]
    half = HEAD_DIM // 2
    inv = 1.0 / (ROPE_BASE ** (np.arange(0, half) * 2.0 / HEAD_DIM))
    pos = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(pos), np.sin(pos)                        # [T, half]

    def rope(v):                                               # v: [T, H, HEAD_DIM]
        a, b = v[..., :half], v[..., half:]
        return np.concatenate([a * cos[:, None, :] - b * sin[:, None, :],
                               a * sin[:, None, :] + b * cos[:, None, :]], axis=-1)

    for l in range(LAYERS):
        p = f"blk.{l}."
        h = np.stack([rmsnorm(x[t], w[p + "attn_norm.weight"]) for t in range(T)])
        q = (h @ w[p + "attn_q.weight"].T + w[p + "attn_q.bias"]).reshape(T, HEADS, HEAD_DIM)
        k = (h @ w[p + "attn_k.weight"].T + w[p + "attn_k.bias"]).reshape(T, KV_HEADS, HEAD_DIM)
        v = (h @ w[p + "attn_v.weight"].T + w[p + "attn_v.bias"]).reshape(T, KV_HEADS, HEAD_DIM)
        q, k = rope(q), rope(k)

        out = np.zeros((T, HEADS, HEAD_DIM), dtype=np.float32)
        rep = HEADS // KV_HEADS
        for t in range(T):
            for hh in range(HEADS):
                kv = hh // rep
                s = (k[:t + 1, kv, :] @ q[t, hh, :]) / np.sqrt(HEAD_DIM)
                s = np.exp(s - s.max())
                s /= s.sum()
                out[t, hh, :] = s @ v[:t + 1, kv, :]
        x = x + out.reshape(T, HEADS * HEAD_DIM) @ w[p + "attn_output.weight"].T

        h = np.stack([rmsnorm(x[t], w[p + "ffn_norm.weight"]) for t in range(T)])
        g = h @ w[p + "ffn_gate.weight"].T
        u = h @ w[p + "ffn_up.weight"].T
        x = x + ((g / (1.0 + np.exp(-g))) * u) @ w[p + "ffn_down.weight"].T

    last = rmsnorm(x[-1], w["output_norm.weight"])
    return (last @ w["output.weight"].T).astype(np.float32)


# ---------------------------------------------------------------------------
# GGUF writing
# ---------------------------------------------------------------------------
NORM_KEYS = ("norm", "bias")


def write_model(path, w, tokens, types, merges, quant):
    wr = GGUFWriter(path, "qwen2")
    wr.add_name("tiny-test-qwen2")
    wr.add_context_length(CTX)
    wr.add_embedding_length(DIM)
    wr.add_block_count(LAYERS)
    wr.add_feed_forward_length(HIDDEN)
    wr.add_head_count(HEADS)
    wr.add_head_count_kv(KV_HEADS)
    wr.add_layer_norm_rms_eps(EPS)
    wr.add_rope_freq_base(ROPE_BASE)
    wr.add_rope_dimension_count(HEAD_DIM)
    wr.add_file_type(1)

    wr.add_tokenizer_model("gpt2")
    wr.add_tokenizer_pre("qwen2")
    wr.add_token_list(tokens)
    wr.add_token_types(types)
    wr.add_token_merges(merges)
    wr.add_bos_token_id(tokens.index("<|endoftext|>"))
    wr.add_eos_token_id(tokens.index("<|im_end|>"))
    wr.add_pad_token_id(tokens.index("<|endoftext|>"))
    wr.add_add_bos_token(False)
    wr.add_chat_template(
        "{% for m in messages %}<|im_start|>{{m['role']}}\n{{m['content']}}<|im_end|>\n{% endfor %}"
        "<|im_start|>assistant\n")

    for name, arr in w.items():
        keep_f32 = any(k in name for k in NORM_KEYS) or arr.ndim == 1
        t = GGMLQuantizationType.F32 if keep_f32 else quant
        if t != GGMLQuantizationType.F32 and arr.shape[-1] % 256 != 0 and t.name.endswith("_K"):
            t = GGMLQuantizationType.Q8_0
        data = quantize(arr, t) if t != GGMLQuantizationType.F32 else arr
        wr.add_tensor(name, data, raw_dtype=t)

    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    tokens, types, merges = build_tokenizer()
    vocab = len(tokens)
    print(f"vocab={vocab} merges={len(merges)}")
    w = make_weights(vocab)

    variants = {
        "f32":  GGMLQuantizationType.F32,
        "q8_0": GGMLQuantizationType.Q8_0,
        "q4_0": GGMLQuantizationType.Q4_0,
        "q4_k": GGMLQuantizationType.Q4_K,
        "q6_k": GGMLQuantizationType.Q6_K,
    }
    for tag, t in variants.items():
        p = os.path.join(outdir, f"tiny-{tag}.gguf")
        write_model(p, w, tokens, types, merges, t)
        print(f"  wrote {p}  ({os.path.getsize(p)/1024:.0f} KB, {t.name})")

    # Reference logits for a fixed token sequence, computed by the NumPy model.
    # One set per quantization: the weights are read back from the GGUF file and
    # dequantized with the OFFICIAL reference dequantizer, so the C engine can be
    # held to a tight tolerance for every quantization, not just fp32.
    from gguf import GGUFReader

    toks = [tokens.index("<|im_start|>")] + list(b"Hello world, this is a test.") + \
           [tokens.index("<|im_end|>")]

    def load_back(path):
        r = GGUFReader(path)
        out = {}
        for t in r.tensors:
            arr = np.array(t.data)
            d = arr.astype(np.float32) if t.tensor_type.name == "F32" \
                else quants.dequantize(arr, t.tensor_type)
            out[t.name] = np.ascontiguousarray(d.astype(np.float32))
        return out

    with open(os.path.join(outdir, "ref_logits.bin"), "wb") as f:
        f.write(b"RLOG")
        f.write(struct.pack("<III", len(variants), len(toks), vocab))
        f.write(np.array(toks, dtype=np.int32).tobytes())
        for tag in variants:
            wq = load_back(os.path.join(outdir, f"tiny-{tag}.gguf"))
            lg = reference_forward(wq, toks).astype(np.float32)
            f.write(tag.encode().ljust(8, b"\0"))
            f.write(lg.tobytes())
            print(f"  reference logits [{tag:5s}] mean {lg.mean():+.4f} std {lg.std():.4f} "
                  f"argmax {int(lg.argmax())}")
    print(f"  wrote {outdir}/ref_logits.bin  ({len(toks)} tokens, vocab {vocab})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests")
