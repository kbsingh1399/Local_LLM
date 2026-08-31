#ifndef GGUF_TYPES_H
#define GGUF_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#define GGUF_MAGIC 0x46554747 // "GGUF" in little endian

// GGUF Metadata Value Types
enum gguf_type {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
    GGUF_TYPE_COUNT,
};

// GGML Tensor Data Quantization Types
enum ggml_type {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15,
    GGML_TYPE_I8   = 16,
    GGML_TYPE_I16  = 17,
    GGML_TYPE_I32  = 18,
    GGML_TYPE_COUNT,
};

typedef uint16_t ggml_fp16_t;

// Q4_0: 32 weights per block
#pragma pack(push, 1)
typedef struct {
    ggml_fp16_t d;          // delta (fp16 scale)
    uint8_t qs[16];         // 32 nibbles (4-bit signed ints stored as unsigned with offset 8)
} block_q4_0;

// Q4_1: 32 weights per block
typedef struct {
    ggml_fp16_t d;          // delta (fp16 scale)
    ggml_fp16_t m;          // min (fp16 min)
    uint8_t qs[16];         // 32 nibbles (4-bit unsigned ints)
} block_q4_1;

// Q8_0: 32 weights per block
typedef struct {
    ggml_fp16_t d;          // delta (fp16 scale)
    int8_t  qs[32];         // 32 int8 weights
} block_q8_0;

// Q4_K: 256 weights per super-block
typedef struct {
    ggml_fp16_t d;          // super-block scale (fp16)
    ggml_fp16_t dmin;       // super-block min (fp16)
    uint8_t scales[12];     // 6-bit scales and mins
    uint8_t qs[128];        // 256 4-bit weights
} block_q4_K;

// Q6_K: 256 weights per super-block
typedef struct {
    uint8_t ql[128];        // lower 4-bits of 256 weights
    uint8_t qh[64];         // upper 2-bits of 256 weights
    int8_t  scales[16];     // 16 8-bit scales
    ggml_fp16_t d;          // fp16 scale
} block_q6_K;
#pragma pack(pop)

#include <immintrin.h>

// Fast Hardware FP16 to FP32 conversion using x86 F16C / AVX2
static inline float fp16_to_fp32(ggml_fp16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    __m128 f = _mm_cvtph_ps(v);
    return _mm_cvtss_f32(f);
}

// Fast Hardware FP32 to FP16 conversion using x86 F16C / AVX2
static inline ggml_fp16_t fp32_to_fp16(float f) {
    __m128 v = _mm_set_ss(f);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (ggml_fp16_t)_mm_cvtsi128_si32(h);
}

// Block size (number of elements per block)
static inline int ggml_blck_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return 1;
        case GGML_TYPE_F16:  return 1;
        case GGML_TYPE_Q4_0: return 32;
        case GGML_TYPE_Q4_1: return 32;
        case GGML_TYPE_Q8_0: return 32;
        case GGML_TYPE_Q4_K: return 256;
        case GGML_TYPE_Q6_K: return 256;
        default: return 1;
    }
}

// Type size in bytes per block
static inline size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return sizeof(float);
        case GGML_TYPE_F16:  return sizeof(ggml_fp16_t);
        case GGML_TYPE_Q4_0: return sizeof(block_q4_0); // 18 bytes
        case GGML_TYPE_Q4_1: return sizeof(block_q4_1); // 20 bytes
        case GGML_TYPE_Q8_0: return sizeof(block_q8_0); // 34 bytes
        case GGML_TYPE_Q4_K: return sizeof(block_q4_K); // 144 bytes
        case GGML_TYPE_Q6_K: return sizeof(block_q6_K); // 210 bytes
        default: return 0;
    }
}

static inline const char* ggml_type_name(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return "F32";
        case GGML_TYPE_F16:  return "F16";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q4_1: return "Q4_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        default: return "UNKNOWN";
    }
}

#endif // GGUF_TYPES_H
