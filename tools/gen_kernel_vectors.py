#!/usr/bin/env python3
"""
Generate golden test vectors for the C kernels using the OFFICIAL `gguf`
Python package (the same reference implementation llama.cpp ships).

For every quantization type we emit:
  * the raw quantized bytes (random bit patterns => adversarial coverage, or
    real quantization output where the reference quantizer exists)
  * the reference dequantized fp32 row  (bit-exact target for our C dequantizer)
  * a random activation vector y
  * the reference dot product sum(dequant(x) * y) in float64

The C harness (tests/test_kernels.c) must reproduce the dequantization
bit-exactly and the dot product within the tolerance implied by int8
activation quantization.

Usage:  python tools/gen_kernel_vectors.py out.bin
"""
import struct
import sys

import numpy as np
from gguf import GGML_QUANT_SIZES
from gguf import quants
from gguf.constants import GGMLQuantizationType as T

# ggml type id -> (name, has reference quantizer)
TYPES = [
    (T.F32,    0),
    (T.F16,    1),
    (T.Q4_0,   2),
    (T.Q4_1,   3),
    (T.Q5_0,   6),
    (T.Q5_1,   7),
    (T.Q8_0,   8),
    (T.Q2_K,  10),
    (T.Q3_K,  11),
    (T.Q4_K,  12),
    (T.Q5_K,  13),
    (T.Q6_K,  14),
    (T.IQ4_NL, 20),
    (T.BF16,  30),
]

N_ROWS = 8

# Byte offsets of the fp16 scale fields inside each block, so that randomly
# generated bit patterns still decode to realistic (finite) weights.
FP16_FIELDS = {
    T.Q2_K:   (84, [80, 82]),
    T.Q3_K:   (110, [108]),
    T.Q4_K:   (144, [0, 2]),
    T.Q5_K:   (176, [0, 2]),
    T.Q6_K:   (210, [208]),
    T.IQ4_NL: (18, [0]),
}


def sanitize_scales(raw: np.ndarray, t, rng) -> np.ndarray:
    """Overwrite fp16 scale fields of random blocks with realistic values."""
    if t not in FP16_FIELDS:
        return raw
    stride, offs = FP16_FIELDS[t]
    raw = raw.copy()
    nb = raw.size // stride
    for b in range(nb):
        for off in offs:
            d = np.float16(rng.standard_normal() * 0.05)
            raw[b * stride + off: b * stride + off + 2] = np.frombuffer(d.tobytes(), dtype=np.uint8)
    return raw


def main(out_path: str) -> None:
    rng = np.random.default_rng(1337)
    cases = []

    for t, ggml_id in TYPES:
        blck, tsize = GGML_QUANT_SIZES[t]
        # row length: 1024 elements for 32-block types, 1024 (4 super-blocks) for K
        n = 1024 if blck <= 32 else 1024
        n = (n // blck) * blck
        nblocks = n // blck

        for row in range(N_ROWS):
            ref = None
            for _attempt in range(64):
                try:
                    x = (rng.standard_normal(n) * 0.35).astype(np.float32)
                    raw = quants.quantize(x.reshape(1, n), t)[0]
                    mode = "quantized"
                except NotImplementedError:
                    # No reference quantizer (K-quants / IQ4_NL): use random bit
                    # patterns. This is *stronger* than real data - it exercises
                    # every branch of the scale/min unpacking logic.
                    raw = rng.integers(0, 256, size=nblocks * tsize, dtype=np.uint8)
                    raw = sanitize_scales(raw, t, rng)
                    mode = "random-bits"
                raw = np.frombuffer(np.ascontiguousarray(raw).tobytes(), dtype=np.uint8)
                cand = quants.dequantize(raw.reshape(1, -1), t)[0].astype(np.float32)
                assert cand.size == n, (t.name, cand.size, n)
                # random fp16 scale fields can decode to inf/nan - retry those
                if np.all(np.isfinite(cand)) and np.max(np.abs(cand)) < 1e4:
                    ref = cand
                    break
            if ref is None:
                continue

            y = (rng.standard_normal(n) * 0.8).astype(np.float32)
            dot = float(np.dot(ref.astype(np.float64), y.astype(np.float64)))
            cases.append((ggml_id, n, raw.tobytes(), ref.tobytes(), y.tobytes(), dot, t.name, mode))

    with open(out_path, "wb") as f:
        f.write(b"KTST")
        f.write(struct.pack("<I", len(cases)))
        for ggml_id, n, raw, ref, y, dot, name, mode in cases:
            f.write(struct.pack("<III", ggml_id, n, len(raw)))
            f.write(raw)
            f.write(ref)
            f.write(y)
            f.write(struct.pack("<d", dot))

    kinds = sorted({(c[6], c[7]) for c in cases})
    print(f"wrote {len(cases)} cases -> {out_path}")
    for name, mode in kinds:
        print(f"   {name:8s} [{mode}]")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/kernel_vectors.bin")
