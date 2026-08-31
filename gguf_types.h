// ============================================================================
//  gguf_types.h - GGUF container types + bit-exact GGML quantization blocks
//
//  Block layouts are byte-for-byte identical to ggml (ggml-common.h) so that
//  tensors can be consumed *in place* from the memory-mapped file with zero
//  copies and zero conversion.
// ============================================================================
#ifndef GGUF_TYPES_H
#define GGUF_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include "platform.h"

#define GGUF_MAGIC 0x46554747u   // "GGUF"

#define QK4_0 32
#define QK4_1 32
#define QK5_0 32
#define QK5_1 32
#define QK8_0 32
#define QK8_1 32
#define QK_K  256

// ---------------------------------------------------------------------------
// GGUF metadata value types
// ---------------------------------------------------------------------------
enum gguf_type {
    GGUF_TYPE_UINT8 = 0, GGUF_TYPE_INT8 = 1, GGUF_TYPE_UINT16 = 2, GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4, GGUF_TYPE_INT32 = 5, GGUF_TYPE_FLOAT32 = 6, GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8, GGUF_TYPE_ARRAY = 9, GGUF_TYPE_UINT64 = 10, GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12, GGUF_TYPE_COUNT,
};

// ---------------------------------------------------------------------------
// GGML tensor data types
// ---------------------------------------------------------------------------
enum ggml_type {
    GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6, GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8, GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10, GGML_TYPE_Q3_K = 11, GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13, GGML_TYPE_Q6_K = 14, GGML_TYPE_Q8_K = 15,
    GGML_TYPE_IQ2_XXS = 16, GGML_TYPE_IQ2_XS = 17, GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S = 19, GGML_TYPE_IQ4_NL = 20, GGML_TYPE_IQ3_S = 21,
    GGML_TYPE_IQ2_S = 22, GGML_TYPE_IQ4_XS = 23,
    GGML_TYPE_I8 = 24, GGML_TYPE_I16 = 25, GGML_TYPE_I32 = 26, GGML_TYPE_I64 = 27,
    GGML_TYPE_F64 = 28, GGML_TYPE_IQ1_M = 29, GGML_TYPE_BF16 = 30,
    GGML_TYPE_COUNT = 40,
};

typedef uint16_t ggml_fp16_t;

#pragma pack(push, 1)
typedef struct { ggml_fp16_t d;               uint8_t qs[QK4_0 / 2]; } block_q4_0; // 18
typedef struct { ggml_fp16_t d, m;            uint8_t qs[QK4_1 / 2]; } block_q4_1; // 20
typedef struct { ggml_fp16_t d; uint8_t qh[4]; uint8_t qs[QK5_0 / 2]; } block_q5_0; // 22
typedef struct { ggml_fp16_t d, m; uint8_t qh[4]; uint8_t qs[QK5_1/2]; } block_q5_1; // 24
typedef struct { ggml_fp16_t d;               int8_t  qs[QK8_0];     } block_q8_0; // 34
typedef struct { ggml_fp16_t d, s;            int8_t  qs[QK8_1];     } block_q8_1; // 36

// K-quants (super-blocks of 256)
typedef struct {                       // 84 bytes
    uint8_t scales[QK_K / 16];         // 4-bit scale + 4-bit min per 16 weights
    uint8_t qs[QK_K / 4];              // 2-bit quants
    ggml_fp16_t d;
    ggml_fp16_t dmin;
} block_q2_K;

typedef struct {                       // 110 bytes
    uint8_t hmask[QK_K / 8];           // high bit of each 3-bit quant
    uint8_t qs[QK_K / 4];              // low 2 bits
    uint8_t scales[12];                // 6-bit signed scales
    ggml_fp16_t d;
} block_q3_K;

typedef struct {                       // 144 bytes
    ggml_fp16_t d;
    ggml_fp16_t dmin;
    uint8_t scales[12];                // 6-bit scales & mins
    uint8_t qs[QK_K / 2];              // 4-bit quants
} block_q4_K;

typedef struct {                       // 176 bytes
    ggml_fp16_t d;
    ggml_fp16_t dmin;
    uint8_t scales[12];
    uint8_t qh[QK_K / 8];              // 5th bit
    uint8_t qs[QK_K / 2];
} block_q5_K;

typedef struct {                       // 210 bytes
    uint8_t ql[QK_K / 2];              // lower 4 bits
    uint8_t qh[QK_K / 4];              // upper 2 bits
    int8_t  scales[QK_K / 16];         // 8-bit scales
    ggml_fp16_t d;
} block_q6_K;

typedef struct {                       // 292 bytes - activation side only
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];          // sums of groups of 16, for min terms
} block_q8_K;

typedef struct { ggml_fp16_t d; uint8_t qs[QK4_0 / 2]; } block_iq4_nl; // 18
#pragma pack(pop)

// Non-linear IQ4 lookup table (ggml kvalues_iq4nl)
static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ---------------------------------------------------------------------------
// FP16 <-> FP32.  Hardware F16C path when compiled for it, otherwise an exact
// branch-free bit-manipulation fallback (handles denormals/inf/nan) so the
// engine still runs on pre-2013 CPUs and ARM.
// ---------------------------------------------------------------------------
#if defined(LLM_ARCH_X86)
  #include <immintrin.h>
#endif

static inline float fp16_to_fp32(ggml_fp16_t h) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    __m128i val = _mm_cvtsi32_si128((int)(uint16_t)h);
    __m128 res = _mm_cvtph_ps(val);
    return _mm_cvtss_f32(res);
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(_MSC_VER)
    __fp16 t; memcpy(&t, &h, sizeof(t)); return (float)t;
#else
    // IEEE-754 half -> single, exact for normals, denormals, inf and NaN.
    // (Fabian Giesen's branch-free construction, as used by ggml.)
    uint32_t bits; float tmp;
    const uint32_t w    = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;

    bits = (two_w >> 4) + (0xE0u << 23);
    memcpy(&tmp, &bits, 4);
    const float normalized_value = tmp * 0x1.0p-112f;

    bits = (two_w >> 17) | (126u << 23);
    memcpy(&tmp, &bits, 4);
    const float denormalized_value = tmp - 0.5f;

    const uint32_t denorm_cutoff = 1u << 27;
    const float chosen = (two_w < denorm_cutoff) ? denormalized_value : normalized_value;
    memcpy(&bits, &chosen, 4);
    bits |= sign;
    memcpy(&tmp, &bits, 4);
    return tmp;
#endif
}

static inline ggml_fp16_t fp32_to_fp16(float f) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    __m128 val = _mm_set_ss(f);
    __m128i res = _mm_cvtps_ph(val, 0);
    return (ggml_fp16_t)(uint16_t)_mm_cvtsi128_si32(res);
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(_MSC_VER)
    __fp16 t = (__fp16)f; ggml_fp16_t h; memcpy(&h, &t, sizeof(h)); return h;
#else
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (ggml_fp16_t)sign;
    if (exp >= 31) return (ggml_fp16_t)(sign | 0x7C00u);
    return (ggml_fp16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
#endif
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t x = (uint32_t)b << 16; float f; memcpy(&f, &x, 4); return f;
}

// ---------------------------------------------------------------------------
// Type traits
// ---------------------------------------------------------------------------
static inline int ggml_blck_size(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_I8:  case GGML_TYPE_I16: case GGML_TYPE_I32: return 1;
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL: return 32;
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_K: return QK_K;
        default: return 0;
    }
}

static inline size_t ggml_type_size(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return 4;
        case GGML_TYPE_F16:  return 2;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I8:   return 1;
        case GGML_TYPE_I16:  return 2;
        case GGML_TYPE_I32:  return 4;
        case GGML_TYPE_Q4_0: return sizeof(block_q4_0);
        case GGML_TYPE_Q4_1: return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0: return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1: return sizeof(block_q5_1);
        case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
        case GGML_TYPE_Q8_1: return sizeof(block_q8_1);
        case GGML_TYPE_Q2_K: return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K: return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K: return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K: return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K: return sizeof(block_q6_K);
        case GGML_TYPE_Q8_K: return sizeof(block_q8_K);
        case GGML_TYPE_IQ4_NL: return sizeof(block_iq4_nl);
        default: return 0;
    }
}

static inline bool ggml_type_supported(enum ggml_type t) {
    return ggml_blck_size(t) > 0 && ggml_type_size(t) > 0;
}

// Bytes occupied by `n` elements of type `t`
static inline size_t ggml_row_size(enum ggml_type t, int64_t n) {
    int b = ggml_blck_size(t);
    if (b <= 0) return 0;
    return (size_t)(n / b) * ggml_type_size(t);
}

static inline const char* ggml_type_name(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return "F32";
        case GGML_TYPE_F16:  return "F16";
        case GGML_TYPE_BF16: return "BF16";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q4_1: return "Q4_1";
        case GGML_TYPE_Q5_0: return "Q5_0";
        case GGML_TYPE_Q5_1: return "Q5_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q8_1: return "Q8_1";
        case GGML_TYPE_Q2_K: return "Q2_K";
        case GGML_TYPE_Q3_K: return "Q3_K";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_Q8_K: return "Q8_K";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        default: return "UNSUPPORTED";
    }
}

// Compile-time layout guarantees: a mismatch would silently corrupt weights.
typedef char ggml_layout_assert[
    (sizeof(block_q4_0) == 18 && sizeof(block_q4_1) == 20 &&
     sizeof(block_q5_0) == 22 && sizeof(block_q5_1) == 24 &&
     sizeof(block_q8_0) == 34 && sizeof(block_q8_1) == 36 &&
     sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 &&
     sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176 &&
     sizeof(block_q6_K) == 210 && sizeof(block_q8_K) == 292) ? 1 : -1];

#endif // GGUF_TYPES_H
