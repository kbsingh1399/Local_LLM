// ============================================================================
//  kernels_impl.h - Quantized dot-product kernels.
//
//  This file is compiled MULTIPLE times, once per ISA level, via the wrapper
//  TUs kernels_generic.c / kernels_avx2.c / kernels_avx512.c / kernels_neon.c.
//  Every symbol is mangled with KN(x) so the variants can coexist and be
//  selected at runtime.
//
//  Strategy (same as llama.cpp, hand-tuned):
//    * The activation vector is quantized ONCE per matmul into int8
//      (block_q8_1 for 32-blocked types, block_q8_K for K-quants).
//    * Dot products then run entirely in the integer pipeline:
//      _mm256_maddubs_epi16 + _mm256_madd_epi16, or a single
//      _mm256_dpbusd_epi32 when AVX-VNNI / AVX512-VNNI is present.
//    * Only one fp32 multiply-add per 32-element block (the scale) remains.
// ============================================================================

#include "platform.h"   // must be first: sets POSIX feature-test macros
#include <math.h>
#include <stdlib.h>
#include "kernels.h"

#ifndef KN
#error "KN(name) mangling macro must be defined before including kernels_impl.h"
#endif

#if defined(__AVX2__)
    #define LLM_HAVE_AVX2 1
    #include <immintrin.h>
#endif
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512BW__)
    #define LLM_HAVE_AVX512 1
#endif
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
    #define LLM_HAVE_VNNI 1
#elif defined(_MSC_VER) && defined(LLM_HAVE_AVX512)
    // MSVC does not define __AVX512VNNI__; /arch:AVX512 exposes the intrinsic
    // and the runtime dispatcher still checks CPUID before using this variant.
    #define LLM_HAVE_VNNI 1
#endif
// MSVC has no __F16C__/__FMA__ macros - /arch:AVX2 implies both.
#if defined(__F16C__) || (defined(_MSC_VER) && defined(LLM_HAVE_AVX2))
    #define LLM_HAVE_F16C 1
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    #define LLM_HAVE_NEON 1
    #include <arm_neon.h>
#endif

// ============================================================================
//  Low-level SIMD helpers
// ============================================================================
#if defined(LLM_HAVE_AVX2)

static LLM_INLINE float KN(hsum_ps)(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

static LLM_INLINE int KN(hsum_epi32)(__m256i x) {
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, _MM_SHUFFLE(1, 0, 3, 2)));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(r);
}

// acc += unsigned(x) . signed(y)   (32 int8 lanes -> 8 int32 lanes)
static LLM_INLINE __m256i KN(dpbusd)(__m256i acc, __m256i xu, __m256i yi) {
#if defined(LLM_HAVE_VNNI)
    return _mm256_dpbusd_epi32(acc, xu, yi);
#else
    const __m256i p16 = _mm256_maddubs_epi16(xu, yi);       // u8*i8 -> i16 pairs
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return _mm256_add_epi32(acc, p32);
#endif
}

// acc += signed(x) . signed(y)  via the sign trick
static LLM_INLINE __m256i KN(dpbssd)(__m256i acc, __m256i xi, __m256i yi) {
    const __m256i ax = _mm256_sign_epi8(xi, xi);            // |x|  (unsigned)
    const __m256i sy = _mm256_sign_epi8(yi, xi);            // y * sign(x)
    return KN(dpbusd)(acc, ax, sy);
}

// 16 bytes: low nibbles of the 16 input bytes, then high nibbles (ggml order)
static LLM_INLINE __m256i KN(nibbles32)(const uint8_t* p) {
    const __m128i t = _mm_loadu_si128((const __m128i*)p);
    const __m256i b = _mm256_set_m128i(_mm_srli_epi16(t, 4), t);
    return _mm256_and_si256(_mm256_set1_epi8(0xF), b);
}

// Expand the 32 bits of qh into 32 lanes of 0x00 / 0xFF (ggml layout: bit i
// belongs to element i).
static LLM_INLINE __m256i KN(mask_from_bits32)(const uint8_t* p) {
    uint32_t x32; memcpy(&x32, p, 4);
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                           0x0101010101010101LL, 0x0000000000000000LL);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int)x32), shuf);
    bytes = _mm256_or_si256(bytes, _mm256_set1_epi64x((long long)0x7fbfdfeff7fbfdfeULL));
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}

// dot product of 16 int16 lanes - used for the "minimum" correction term of
// Q2_K/Q4_K/Q5_K, which is otherwise a scalar loop as expensive as the kernel.
static LLM_INLINE int KN(dot16_i16)(const __m256i a, const __m256i b) {
    return KN(hsum_epi32)(_mm256_madd_epi16(a, b));
}

// acc32 += scale * (unsigned q . signed y)   over 32 int8 lanes
static LLM_INLINE __m256i KN(acc_su)(__m256i acc, __m256i qu, __m256i yi, int scale) {
    const __m256i p16 = _mm256_maddubs_epi16(qu, yi);           // |p| <= 15*127*2
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)scale)));
}

// acc32 += (s0 * first 16 lanes + s1 * last 16 lanes) of signed q . signed y.
// This is the trick that makes per-16 scale K-quants (Q6_K/Q3_K/Q2_K) fast:
// one maddubs gives 16 int16 partial sums that line up with the scale groups.
static LLM_INLINE __m256i KN(acc_ss2)(__m256i acc, __m256i qi, __m256i yi, int s0, int s1) {
    const __m256i ax  = _mm256_sign_epi8(qi, qi);
    const __m256i sy  = _mm256_sign_epi8(yi, qi);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i sc  = _mm256_set_m128i(_mm_set1_epi16((short)s1), _mm_set1_epi16((short)s0));
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc));
}

// same, but the 32 quants are unsigned (Q2_K)
static LLM_INLINE __m256i KN(acc_su2)(__m256i acc, __m256i qu, __m256i yi, int s0, int s1) {
    const __m256i p16 = _mm256_maddubs_epi16(qu, yi);
    const __m256i sc  = _mm256_set_m128i(_mm_set1_epi16((short)s1), _mm_set1_epi16((short)s0));
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc));
}

// Fast vectorised expf (max rel. error ~1e-6) - avoids libm calls in softmax
static LLM_INLINE __m256 KN(exp256_ps)(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-88.376262f), hi = _mm256_set1_ps(88.376262f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    __m256 f = _mm256_mul_ps(x, log2e);
    __m256 r = _mm256_round_ps(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 t = _mm256_sub_ps(f, r);                          // t in [-0.5, 0.5]
    // 2^t polynomial (degree 5, minimax)
    __m256 p = _mm256_set1_ps(1.3392029e-3f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(9.6180399e-3f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(5.5504109e-2f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(2.4022652e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(6.9314718e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(r), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}
#endif // LLM_HAVE_AVX2

// ---------------------------------------------------------------------------
// Portable int8 dot helpers (used by every K-quant kernel)
// ---------------------------------------------------------------------------
static LLM_INLINE int KN(dot_i8)(const int8_t* a, const int8_t* b, int n) {
#if defined(LLM_HAVE_AVX2)
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32)
        acc = KN(dpbssd)(acc, _mm256_loadu_si256((const __m256i*)(a + i)),
                              _mm256_loadu_si256((const __m256i*)(b + i)));
    int s = KN(hsum_epi32)(acc);
    for (; i < n; i++) s += (int)a[i] * (int)b[i];
    return s;
#elif defined(LLM_HAVE_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    // SDOT: the ARM equivalent of VNNI - 16 MACs per instruction
    for (; i + 16 <= n; i += 16)
        acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
#else
    for (; i + 16 <= n; i += 16) {
        const int8x16_t va = vld1q_s8(a + i), vb = vld1q_s8(b + i);
        int16x8_t p = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        p = vmlal_s8(p, vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, p);
    }
#endif
    int s = vaddvq_s32(acc);
    for (; i < n; i++) s += (int)a[i] * (int)b[i];
    return s;
#else
    int s = 0;
    for (int i = 0; i < n; i++) s += (int)a[i] * (int)b[i];
    return s;
#endif
}

static LLM_INLINE int KN(dot_u8i8)(const uint8_t* a, const int8_t* b, int n) {
#if defined(LLM_HAVE_AVX2)
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32)
        acc = KN(dpbusd)(acc, _mm256_loadu_si256((const __m256i*)(a + i)),
                              _mm256_loadu_si256((const __m256i*)(b + i)));
    int s = KN(hsum_epi32)(acc);
    for (; i < n; i++) s += (int)a[i] * (int)b[i];
    return s;
#else
    int s = 0;
    for (int i = 0; i < n; i++) s += (int)a[i] * (int)b[i];
    return s;
#endif
}

// ============================================================================
//  Activation quantizers
// ============================================================================

// block_q8_1: d (fp16), s = d * sum(qs) (fp16), qs[32]
static void KN(quantize_row_q8_1)(const float* LLM_RESTRICT x, void* LLM_RESTRICT vy, int n) {
    block_q8_1* y = (block_q8_1*)vy;
    const int nb = n / QK8_1;
    for (int i = 0; i < nb; i++) {
        const float* xb = x + i * QK8_1;
        float amax = 0.0f;
#if defined(LLM_HAVE_AVX2)
        __m256 m = _mm256_setzero_ps();
        const __m256 sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        for (int j = 0; j < QK8_1; j += 8)
            m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(xb + j), sign));
        LLM_ALIGN(32) float tmp[8];
        _mm256_store_ps(tmp, m);
        for (int j = 0; j < 8; j++) if (tmp[j] > amax) amax = tmp[j];
#else
        for (int j = 0; j < QK8_1; j++) { float v = fabsf(xb[j]); if (v > amax) amax = v; }
#endif
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        int sum = 0;
        for (int j = 0; j < QK8_1; j++) {
            int q = (int)lrintf(xb[j] * id);
            if (q > 127) q = 127; else if (q < -128) q = -128;
            y[i].qs[j] = (int8_t)q;
            sum += q;
        }
        y[i].d = fp32_to_fp16(d);
        y[i].s = fp32_to_fp16(d * (float)sum);
    }
}

// block_q8_K: d (f32), qs[256], bsums[16] (sum of each group of 16)
static void KN(quantize_row_q8_K)(const float* LLM_RESTRICT x, void* LLM_RESTRICT vy, int n) {
    block_q8_K* y = (block_q8_K*)vy;
    const int nb = n / QK_K;
    for (int i = 0; i < nb; i++) {
        const float* xb = x + i * QK_K;
        float amax = 0.0f;
        for (int j = 0; j < QK_K; j++) { float v = fabsf(xb[j]); if (v > amax) amax = v; }
        const float d  = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = d;
        for (int g = 0; g < QK_K / 16; g++) {
            int bsum = 0;
            for (int j = 0; j < 16; j++) {
                int q = (int)lrintf(xb[g * 16 + j] * id);
                if (q > 127) q = 127; else if (q < -128) q = -128;
                y[i].qs[g * 16 + j] = (int8_t)q;
                bsum += q;
            }
            y[i].bsums[g] = (int16_t)bsum;
        }
    }
}

// ============================================================================
//  32-block quantization dot products (activation = block_q8_1)
// ============================================================================

static float KN(vec_dot_q4_0)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q4_0* LLM_RESTRICT x = (const block_q4_0*)vx;
    const block_q8_1* LLM_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / QK4_0;
    float sumf = 0.0f;
#if defined(LLM_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        // nibbles -> signed [-8,7]
        const __m256i q  = _mm256_sub_epi8(KN(nibbles32)(x[i].qs), _mm256_set1_epi8(8));
        const __m256i yq = _mm256_loadu_si256((const __m256i*)y[i].qs);
        const __m256i s  = KN(dpbssd)(_mm256_setzero_si256(), q, yq);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
    }
    sumf = KN(hsum_ps)(acc);
#else
    for (int i = 0; i < nb; i++) {
        int isum = 0;
        for (int j = 0; j < QK4_0 / 2; j++) {
            const int v0 = (int)(x[i].qs[j] & 0x0F) - 8;
            const int v1 = (int)(x[i].qs[j] >> 4)   - 8;
            isum += v0 * y[i].qs[j] + v1 * y[i].qs[j + 16];
        }
        sumf += fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d) * (float)isum;
    }
#endif
    return sumf;
}

static float KN(vec_dot_q4_1)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q4_1* LLM_RESTRICT x = (const block_q4_1*)vx;
    const block_q8_1* LLM_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / QK4_1;
    float sumf = 0.0f;
#if defined(LLM_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i q  = KN(nibbles32)(x[i].qs);                 // unsigned 0..15
        const __m256i yq = _mm256_loadu_si256((const __m256i*)y[i].qs);
        const __m256i s  = KN(dpbusd)(_mm256_setzero_si256(), q, yq);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
        sumf += fp16_to_fp32(x[i].m) * fp16_to_fp32(y[i].s);
    }
    sumf += KN(hsum_ps)(acc);
#else
    for (int i = 0; i < nb; i++) {
        int isum = 0;
        for (int j = 0; j < QK4_1 / 2; j++) {
            isum += (int)(x[i].qs[j] & 0x0F) * y[i].qs[j]
                  + (int)(x[i].qs[j] >> 4)   * y[i].qs[j + 16];
        }
        sumf += fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d) * (float)isum
              + fp16_to_fp32(x[i].m) * fp16_to_fp32(y[i].s);
    }
#endif
    return sumf;
}

static float KN(vec_dot_q5_0)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q5_0* LLM_RESTRICT x = (const block_q5_0*)vx;
    const block_q8_1* LLM_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / QK5_0;
    float sumf = 0.0f;
#if defined(LLM_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    const __m256i v16 = _mm256_set1_epi8(16);
    for (int i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i hi = _mm256_and_si256(KN(mask_from_bits32)(x[i].qh), v16);
        const __m256i q  = _mm256_sub_epi8(_mm256_add_epi8(KN(nibbles32)(x[i].qs), hi), v16);
        const __m256i s  = KN(dpbssd)(_mm256_setzero_si256(), q,
                                      _mm256_loadu_si256((const __m256i*)y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
    }
    sumf = KN(hsum_ps)(acc);
#else
    for (int i = 0; i < nb; i++) {
        uint32_t qh; memcpy(&qh, x[i].qh, 4);
        int isum = 0;
        for (int j = 0; j < 16; j++) {
            const int v0 = (int)((x[i].qs[j] & 0x0F) | ((int)((qh >> j) & 1) << 4)) - 16;
            const int v1 = (int)((x[i].qs[j] >> 4)   | ((int)((qh >> (j+16)) & 1) << 4)) - 16;
            isum += v0 * y[i].qs[j] + v1 * y[i].qs[j + 16];
        }
        sumf += fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d) * (float)isum;
    }
#endif
    return sumf;
}

static float KN(vec_dot_q5_1)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q5_1* LLM_RESTRICT x = (const block_q5_1*)vx;
    const block_q8_1* LLM_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / QK5_1;
    float sumf = 0.0f;
#if defined(LLM_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    const __m256i v16 = _mm256_set1_epi8(16);
    for (int i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i hi = _mm256_and_si256(KN(mask_from_bits32)(x[i].qh), v16);
        const __m256i q  = _mm256_add_epi8(KN(nibbles32)(x[i].qs), hi);   // 0..31 unsigned
        const __m256i s  = KN(dpbusd)(_mm256_setzero_si256(), q,
                                      _mm256_loadu_si256((const __m256i*)y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
        sumf += fp16_to_fp32(x[i].m) * fp16_to_fp32(y[i].s);
    }
    sumf += KN(hsum_ps)(acc);
#else
    for (int i = 0; i < nb; i++) {
        uint32_t qh; memcpy(&qh, x[i].qh, 4);
        int isum = 0;
        for (int j = 0; j < 16; j++) {
            const int v0 = (int)((x[i].qs[j] & 0x0F) | ((int)((qh >> j) & 1) << 4));
            const int v1 = (int)((x[i].qs[j] >> 4)   | ((int)((qh >> (j+16)) & 1) << 4));
            isum += v0 * y[i].qs[j] + v1 * y[i].qs[j + 16];
        }
        sumf += fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d) * (float)isum
              + fp16_to_fp32(x[i].m) * fp16_to_fp32(y[i].s);
    }
#endif
    return sumf;
}

static float KN(vec_dot_q8_0)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q8_0* LLM_RESTRICT x = (const block_q8_0*)vx;
    const block_q8_1* LLM_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / QK8_0;
#if defined(LLM_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i s = KN(dpbssd)(_mm256_setzero_si256(),
                                     _mm256_loadu_si256((const __m256i*)x[i].qs),
                                     _mm256_loadu_si256((const __m256i*)y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
    }
    return KN(hsum_ps)(acc);
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++)
        sumf += fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d) * (float)KN(dot_i8)(x[i].qs, y[i].qs, 32);
    return sumf;
#endif
}

static float KN(vec_dot_iq4_nl)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_iq4_nl* LLM_RESTRICT x = (const block_iq4_nl*)vx;
    const block_q8_1*   LLM_RESTRICT y = (const block_q8_1*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
#if defined(LLM_HAVE_AVX2)
    // the whole non-linear codebook fits in one pshufb table
    const __m128i tbl128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m256i tbl = _mm256_set_m128i(tbl128, tbl128);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i q = _mm256_shuffle_epi8(tbl, KN(nibbles32)(x[i].qs));
        const __m256i s = KN(dpbssd)(_mm256_setzero_si256(), q,
                                     _mm256_loadu_si256((const __m256i*)y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
    }
    sumf = KN(hsum_ps)(acc);
#else
    for (int i = 0; i < nb; i++) {
        int isum = 0;
        for (int j = 0; j < 16; j++)
            isum += kvalues_iq4nl[x[i].qs[j] & 0x0F] * y[i].qs[j]
                  + kvalues_iq4nl[x[i].qs[j] >> 4]   * y[i].qs[j + 16];
        sumf += fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d) * (float)isum;
    }
#endif
    return sumf;
}

// ============================================================================
//  K-quant dot products (activation = block_q8_K)
// ============================================================================

// ggml get_scale_min_k4: 6-bit scale + 6-bit min for 8 groups of 32
static LLM_INLINE void KN(unpack_k_scales)(const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    for (int j = 0; j < 4; j++) {
        sc[j] = q[j] & 63;
        mn[j] = q[j + 4] & 63;
    }
    for (int j = 4; j < 8; j++) {
        sc[j] = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        mn[j] = (uint8_t)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static float KN(vec_dot_q4_K)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q4_K* LLM_RESTRICT x = (const block_q4_K*)vx;
    const block_q8_K* LLM_RESTRICT y = (const block_q8_K*)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        uint8_t sc[8], mn[8];
        KN(unpack_k_scales)(x[i].scales, sc, mn);
        const uint8_t* q  = x[i].qs;
        const int8_t*  yq = y[i].qs;
        // 8 scalar terms: measurably faster here than the SIMD equivalent,
        // because it overlaps with the vector unpacking of the next block
        int32_t imin = 0;
        for (int g = 0; g < 8; g++)
            imin += (int)mn[g] * ((int)y[i].bsums[2*g] + y[i].bsums[2*g + 1]);
#if defined(LLM_HAVE_AVX2)
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        __m256i acc = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i b  = _mm256_loadu_si256((const __m256i*)(q + 32*j));
            const __m256i lo = _mm256_and_si256(b, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
            acc = KN(acc_su)(acc, lo, _mm256_loadu_si256((const __m256i*)(yq + 64*j)),      sc[2*j]);
            acc = KN(acc_su)(acc, hi, _mm256_loadu_si256((const __m256i*)(yq + 64*j + 32)), sc[2*j + 1]);
        }
        const int32_t isum = KN(hsum_epi32)(acc);
#else
        int32_t isum = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t lo[32], hi[32];
            for (int l = 0; l < 32; l++) { lo[l] = q[32*j + l] & 0x0F; hi[l] = q[32*j + l] >> 4; }
            isum += (int)sc[2*j]     * KN(dot_u8i8)(lo, yq + 64*j,      32);
            isum += (int)sc[2*j + 1] * KN(dot_u8i8)(hi, yq + 64*j + 32, 32);
        }
#endif
        sumf += y[i].d * (fp16_to_fp32(x[i].d) * (float)isum - fp16_to_fp32(x[i].dmin) * (float)imin);
    }
    return sumf;
}

static float KN(vec_dot_q5_K)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q5_K* LLM_RESTRICT x = (const block_q5_K*)vx;
    const block_q8_K* LLM_RESTRICT y = (const block_q8_K*)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        uint8_t sc[8], mn[8];
        KN(unpack_k_scales)(x[i].scales, sc, mn);
        const uint8_t* q  = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const int8_t*  yq = y[i].qs;
        // 8 scalar terms: measurably faster here than the SIMD equivalent,
        // because it overlaps with the vector unpacking of the next block
        int32_t imin = 0;
        for (int g = 0; g < 8; g++)
            imin += (int)mn[g] * ((int)y[i].bsums[2*g] + y[i].bsums[2*g + 1]);
#if defined(LLM_HAVE_AVX2)
        const __m256i m4  = _mm256_set1_epi8(0x0F);
        const __m256i v16 = _mm256_set1_epi8(16);
        const __m256i hb  = _mm256_loadu_si256((const __m256i*)qh);
        __m256i acc = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i b  = _mm256_loadu_si256((const __m256i*)(q + 32*j));
            const __m256i u1 = _mm256_set1_epi8((char)(1 << (2*j)));
            const __m256i u2 = _mm256_set1_epi8((char)(2 << (2*j)));
            const __m256i a1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, u1), u1), v16);
            const __m256i a2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, u2), u2), v16);
            const __m256i lo = _mm256_add_epi8(_mm256_and_si256(b, m4), a1);
            const __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), a2);
            acc = KN(acc_su)(acc, lo, _mm256_loadu_si256((const __m256i*)(yq + 64*j)),      sc[2*j]);
            acc = KN(acc_su)(acc, hi, _mm256_loadu_si256((const __m256i*)(yq + 64*j + 32)), sc[2*j + 1]);
        }
        const int32_t isum = KN(hsum_epi32)(acc);
#else
        int32_t isum = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; j++) {
            uint8_t lo[32], hi[32];
            for (int l = 0; l < 32; l++) {
                lo[l] = (uint8_t)((q[32*j + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
                hi[l] = (uint8_t)((q[32*j + l] >> 4)   + ((qh[l] & u2) ? 16 : 0));
            }
            isum += (int)sc[2*j]     * KN(dot_u8i8)(lo, yq + 64*j,      32);
            isum += (int)sc[2*j + 1] * KN(dot_u8i8)(hi, yq + 64*j + 32, 32);
            u1 <<= 2; u2 <<= 2;
        }
#endif
        sumf += y[i].d * (fp16_to_fp32(x[i].d) * (float)isum - fp16_to_fp32(x[i].dmin) * (float)imin);
    }
    return sumf;
}

static float KN(vec_dot_q6_K)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q6_K* LLM_RESTRICT x = (const block_q6_K*)vx;
    const block_q8_K* LLM_RESTRICT y = (const block_q8_K*)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        const int8_t*  yq = y[i].qs;
        int32_t isum = 0;
#if defined(LLM_HAVE_AVX2)
        const __m256i m4  = _mm256_set1_epi8(0x0F);
        const __m256i m3  = _mm256_set1_epi8(0x03);
        const __m256i m32 = _mm256_set1_epi8(32);
        __m256i acc = _mm256_setzero_si256();
        for (int c = 0; c < QK_K; c += 128) {
            const __m256i l0 = _mm256_loadu_si256((const __m256i*)(ql + 0));
            const __m256i l1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i h  = _mm256_loadu_si256((const __m256i*)qh);
            const __m256i q0 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(l0, m4),
                               _mm256_slli_epi16(_mm256_and_si256(h, m3), 4)), m32);
            const __m256i q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(l1, m4),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m3), 4)), m32);
            const __m256i q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m3), 4)), m32);
            const __m256i q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m3), 4)), m32);
            acc = KN(acc_ss2)(acc, q0, _mm256_loadu_si256((const __m256i*)(yq +  0)), sc[0], sc[1]);
            acc = KN(acc_ss2)(acc, q1, _mm256_loadu_si256((const __m256i*)(yq + 32)), sc[2], sc[3]);
            acc = KN(acc_ss2)(acc, q2, _mm256_loadu_si256((const __m256i*)(yq + 64)), sc[4], sc[5]);
            acc = KN(acc_ss2)(acc, q3, _mm256_loadu_si256((const __m256i*)(yq + 96)), sc[6], sc[7]);
            ql += 64; qh += 32; sc += 8; yq += 128;
        }
        isum = KN(hsum_epi32)(acc);
#else
        for (int c = 0; c < QK_K; c += 128) {
            int8_t q[128];
            for (int l = 0; l < 32; l++) {
                q[l]      = (int8_t)((int)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                q[l + 32] = (int8_t)((int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                q[l + 64] = (int8_t)((int)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32);
                q[l + 96] = (int8_t)((int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            for (int g = 0; g < 8; g++)
                isum += (int)sc[g] * KN(dot_i8)(q + g * 16, yq + g * 16, 16);
            ql += 64; qh += 32; sc += 8; yq += 128;
        }
#endif
        sumf += y[i].d * fp16_to_fp32(x[i].d) * (float)isum;
    }
    return sumf;
}

static float KN(vec_dot_q3_K)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q3_K* LLM_RESTRICT x = (const block_q3_K*)vx;
    const block_q8_K* LLM_RESTRICT y = (const block_q8_K*)vy;
    const int nb = n / QK_K;
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        uint32_t aux[4];
        memcpy(aux, x[i].scales, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = (const int8_t*)aux;    // 16 x 6-bit, biased by 32

        const uint8_t* q  = x[i].qs;
        const uint8_t* hm = x[i].hmask;
        const int8_t*  yq = y[i].qs;
        int32_t isum = 0;
#if defined(LLM_HAVE_AVX2)
        // (an unsigned +4 bias variant that drops the two sign_epi8 ops was
        //  tried and measured slower on AVX-512, so the signed form stays)
        const __m256i m3  = _mm256_set1_epi8(3);
        const __m256i v4  = _mm256_set1_epi8(4);
        const __m256i hmv = _mm256_loadu_si256((const __m256i*)hm);
        __m256i acc = _mm256_setzero_si256();
        uint8_t m = 1;
        int is = 0;
        for (int c = 0; c < QK_K; c += 128) {
            const __m256i b = _mm256_loadu_si256((const __m256i*)q);
            for (int j = 0; j < 4; j++) {
                const __m256i mv    = _mm256_set1_epi8((char)m);
                const __m256i isset = _mm256_cmpeq_epi8(_mm256_and_si256(hmv, mv), mv);
                const __m256i v     = _mm256_and_si256(_mm256_srli_epi16(b, 2*j), m3);
                const __m256i qv    = _mm256_sub_epi8(v, _mm256_andnot_si256(isset, v4));
                acc = KN(acc_ss2)(acc, qv, _mm256_loadu_si256((const __m256i*)yq),
                                  scales[is] - 32, scales[is + 1] - 32);
                is += 2; yq += 32; m <<= 1;
            }
            q += 32;
        }
        isum = KN(hsum_epi32)(acc);
#else
        uint8_t m = 1;
        int is = 0;
        for (int c = 0; c < QK_K; c += 128) {
            for (int j = 0; j < 4; j++) {
                const int shift = 2 * j;
                int8_t q0[16], q1[16];
                for (int l = 0; l < 16; l++) {
                    q0[l] = (int8_t)((int)((q[l]      >> shift) & 3) - ((hm[l]      & m) ? 0 : 4));
                    q1[l] = (int8_t)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                isum += ((int)scales[is] - 32) * KN(dot_i8)(q0, yq, 16); is++; yq += 16;
                isum += ((int)scales[is] - 32) * KN(dot_i8)(q1, yq, 16); is++; yq += 16;
                m <<= 1;
            }
            q += 32;
        }
#endif
        sumf += y[i].d * fp16_to_fp32(x[i].d) * (float)isum;
    }
    return sumf;
}

static float KN(vec_dot_q2_K)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const block_q2_K* LLM_RESTRICT x = (const block_q2_K*)vx;
    const block_q8_K* LLM_RESTRICT y = (const block_q8_K*)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t* q  = x[i].qs;
        const int8_t*  yq = y[i].qs;
        int32_t isum = 0, imin = 0;
#if defined(LLM_HAVE_AVX2)
        {   // mins = high nibble of each of the 16 scale bytes
            const __m128i sc8  = _mm_loadu_si128((const __m128i*)x[i].scales);
            const __m256i mins = _mm256_cvtepu8_epi16(
                _mm_and_si128(_mm_srli_epi16(sc8, 4), _mm_set1_epi8(0x0F)));
            imin = KN(dot16_i16)(mins, _mm256_loadu_si256((const __m256i*)y[i].bsums));
        }
#else
        for (int g = 0; g < 16; g++)
            imin += (int)(x[i].scales[g] >> 4) * (int)y[i].bsums[g];
#endif
#if defined(LLM_HAVE_AVX2)
        const __m256i m3 = _mm256_set1_epi8(3);
        __m256i acc = _mm256_setzero_si256();
        int is = 0;
        for (int c = 0; c < QK_K; c += 128) {
            const __m256i b = _mm256_loadu_si256((const __m256i*)q);
            for (int j = 0; j < 4; j++) {
                const __m256i v = _mm256_and_si256(_mm256_srli_epi16(b, 2*j), m3);
                acc = KN(acc_su2)(acc, v, _mm256_loadu_si256((const __m256i*)yq),
                                  x[i].scales[is] & 0xF, x[i].scales[is + 1] & 0xF);
                is += 2; yq += 32;
            }
            q += 32;
        }
        isum = KN(hsum_epi32)(acc);
#else
        int is = 0;
        for (int c = 0; c < QK_K; c += 128) {
            for (int j = 0; j < 4; j++) {
                const int shift = 2 * j;
                uint8_t q0[16], q1[16];
                for (int l = 0; l < 16; l++) {
                    q0[l] = (uint8_t)((q[l]      >> shift) & 3);
                    q1[l] = (uint8_t)((q[l + 16] >> shift) & 3);
                }
                isum += (int)(x[i].scales[is]     & 0xF) * KN(dot_u8i8)(q0, yq, 16); yq += 16;
                isum += (int)(x[i].scales[is + 1] & 0xF) * KN(dot_u8i8)(q1, yq, 16); yq += 16;
                is += 2;
            }
            q += 32;
        }
#endif
        sumf += y[i].d * (fp16_to_fp32(x[i].d) * (float)isum - fp16_to_fp32(x[i].dmin) * (float)imin);
    }
    return sumf;
}

// ============================================================================
//  Float dot products (activation = raw float32)
// ============================================================================
static float KN(vec_dot_f32_impl)(int n, const float* a, const float* b) {
#if defined(LLM_HAVE_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float t = KN(hsum_ps)(_mm256_add_ps(s0, s1));
    for (; i < n; i++) t += a[i] * b[i];
    return t;
#elif defined(LLM_HAVE_NEON)
    float32x4_t s = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) s = vfmaq_f32(s, vld1q_f32(a + i), vld1q_f32(b + i));
    float t = vaddvq_f32(s);
    for (; i < n; i++) t += a[i] * b[i];
    return t;
#else
    float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) { t0 += a[i]*b[i]; t1 += a[i+1]*b[i+1]; t2 += a[i+2]*b[i+2]; t3 += a[i+3]*b[i+3]; }
    float t = t0 + t1 + t2 + t3;
    for (; i < n; i++) t += a[i] * b[i];
    return t;
#endif
}

static float KN(vec_dot_f32)(int n, const void* vx, const void* vy) {
    return KN(vec_dot_f32_impl)(n, (const float*)vx, (const float*)vy);
}

static float KN(vec_dot_f16)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const ggml_fp16_t* x = (const ggml_fp16_t*)vx;
    const float* y = (const float*)vy;
#if defined(LLM_HAVE_AVX2) && defined(LLM_HAVE_F16C)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))),
                             _mm256_loadu_ps(y + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))),
                             _mm256_loadu_ps(y + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))),
                             _mm256_loadu_ps(y + i), s0);
    float t = KN(hsum_ps)(_mm256_add_ps(s0, s1));
    for (; i < n; i++) t += fp16_to_fp32(x[i]) * y[i];
    return t;
#else
    float t = 0.0f;
    for (int i = 0; i < n; i++) t += fp16_to_fp32(x[i]) * y[i];
    return t;
#endif
}

static float KN(vec_dot_bf16)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy) {
    const uint16_t* x = (const uint16_t*)vx;
    const float* y = (const float*)vy;
#if defined(LLM_HAVE_AVX2)
    // bf16 -> f32 is just a 16-bit left shift, so widen and reinterpret
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i w0 = _mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(x + i))), 16);
        const __m256i w1 = _mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(x + i + 8))), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(w0), _mm256_loadu_ps(y + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(w1), _mm256_loadu_ps(y + i + 8), acc1);
    }
    float t = KN(hsum_ps)(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) t += bf16_to_fp32(x[i]) * y[i];
    return t;
#elif defined(LLM_HAVE_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        uint16x4_t h = vld1_u16(x + i);
        uint32x4_t w = vshll_n_u16(h, 16);
        acc = vfmaq_f32(acc, vreinterpretq_f32_u32(w), vld1q_f32(y + i));
    }
    float t = vaddvq_f32(acc);
    for (; i < n; i++) t += bf16_to_fp32(x[i]) * y[i];
    return t;
#else
    float t = 0.0f;
    for (int i = 0; i < n; i++) t += bf16_to_fp32(x[i]) * y[i];
    return t;
#endif
}

// ============================================================================
//  Dequantizers (embeddings / debug / reference)
// ============================================================================
static void KN(dequantize_row)(enum ggml_type type, const void* LLM_RESTRICT vx, float* LLM_RESTRICT y, int n) {
    switch (type) {
    case GGML_TYPE_F32: memcpy(y, vx, (size_t)n * 4); break;
    case GGML_TYPE_F16: {
        const ggml_fp16_t* x = (const ggml_fp16_t*)vx;
        for (int i = 0; i < n; i++) y[i] = fp16_to_fp32(x[i]);
    } break;
    case GGML_TYPE_BF16: {
        const uint16_t* x = (const uint16_t*)vx;
        for (int i = 0; i < n; i++) y[i] = bf16_to_fp32(x[i]);
    } break;
    case GGML_TYPE_Q4_0: {
        const block_q4_0* x = (const block_q4_0*)vx;
        for (int i = 0; i < n / 32; i++) {
            const float d = fp16_to_fp32(x[i].d);
            for (int j = 0; j < 16; j++) {
                y[i*32 + j]      = (float)((int)(x[i].qs[j] & 0x0F) - 8) * d;
                y[i*32 + j + 16] = (float)((int)(x[i].qs[j] >> 4)   - 8) * d;
            }
        }
    } break;
    case GGML_TYPE_Q4_1: {
        const block_q4_1* x = (const block_q4_1*)vx;
        for (int i = 0; i < n / 32; i++) {
            const float d = fp16_to_fp32(x[i].d), m = fp16_to_fp32(x[i].m);
            for (int j = 0; j < 16; j++) {
                y[i*32 + j]      = (float)(x[i].qs[j] & 0x0F) * d + m;
                y[i*32 + j + 16] = (float)(x[i].qs[j] >> 4)   * d + m;
            }
        }
    } break;
    case GGML_TYPE_Q5_0: {
        const block_q5_0* x = (const block_q5_0*)vx;
        for (int i = 0; i < n / 32; i++) {
            const float d = fp16_to_fp32(x[i].d);
            uint32_t qh; memcpy(&qh, x[i].qh, 4);
            for (int j = 0; j < 16; j++) {
                const int xh0 = (int)((qh >> j) & 1) << 4;
                const int xh1 = (int)((qh >> (j + 16)) & 1) << 4;
                y[i*32 + j]      = (float)(((x[i].qs[j] & 0x0F) | xh0) - 16) * d;
                y[i*32 + j + 16] = (float)(((x[i].qs[j] >> 4)   | xh1) - 16) * d;
            }
        }
    } break;
    case GGML_TYPE_Q5_1: {
        const block_q5_1* x = (const block_q5_1*)vx;
        for (int i = 0; i < n / 32; i++) {
            const float d = fp16_to_fp32(x[i].d), m = fp16_to_fp32(x[i].m);
            uint32_t qh; memcpy(&qh, x[i].qh, 4);
            for (int j = 0; j < 16; j++) {
                const int xh0 = (int)((qh >> j) & 1) << 4;
                const int xh1 = (int)((qh >> (j + 16)) & 1) << 4;
                y[i*32 + j]      = (float)((x[i].qs[j] & 0x0F) | xh0) * d + m;
                y[i*32 + j + 16] = (float)((x[i].qs[j] >> 4)   | xh1) * d + m;
            }
        }
    } break;
    case GGML_TYPE_Q8_0: {
        const block_q8_0* x = (const block_q8_0*)vx;
        for (int i = 0; i < n / 32; i++) {
            const float d = fp16_to_fp32(x[i].d);
            for (int j = 0; j < 32; j++) y[i*32 + j] = (float)x[i].qs[j] * d;
        }
    } break;
    case GGML_TYPE_IQ4_NL: {
        const block_iq4_nl* x = (const block_iq4_nl*)vx;
        for (int i = 0; i < n / 32; i++) {
            const float d = fp16_to_fp32(x[i].d);
            for (int j = 0; j < 16; j++) {
                y[i*32 + j]      = (float)kvalues_iq4nl[x[i].qs[j] & 0x0F] * d;
                y[i*32 + j + 16] = (float)kvalues_iq4nl[x[i].qs[j] >> 4]   * d;
            }
        }
    } break;
    case GGML_TYPE_Q2_K: {
        const block_q2_K* x = (const block_q2_K*)vx;
        for (int i = 0; i < n / QK_K; i++) {
            const float d = fp16_to_fp32(x[i].d), min = fp16_to_fp32(x[i].dmin);
            float* o = y + i * QK_K;
            const uint8_t* q = x[i].qs;
            int is = 0;
            for (int nn = 0; nn < QK_K; nn += 128) {
                for (int j = 0; j < 4; j++) {
                    const int shift = 2 * j;
                    uint8_t sc = x[i].scales[is++];
                    float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                    for (int l = 0; l < 16; l++) *o++ = dl * (float)((q[l] >> shift) & 3) - ml;
                    sc = x[i].scales[is++];
                    dl = d * (sc & 0xF); ml = min * (sc >> 4);
                    for (int l = 0; l < 16; l++) *o++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                }
                q += 32;
            }
        }
    } break;
    case GGML_TYPE_Q3_K: {
        const block_q3_K* x = (const block_q3_K*)vx;
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
        for (int i = 0; i < n / QK_K; i++) {
            uint32_t aux[4];
            memcpy(aux, x[i].scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const int8_t* scales = (const int8_t*)aux;
            const float d_all = fp16_to_fp32(x[i].d);
            const uint8_t* q = x[i].qs;
            const uint8_t* hm = x[i].hmask;
            float* o = y + i * QK_K;
            uint8_t m = 1; int is = 0;
            for (int nn = 0; nn < QK_K; nn += 128) {
                for (int j = 0; j < 4; j++) {
                    const int shift = 2 * j;
                    float dl = d_all * (float)(scales[is++] - 32);
                    for (int l = 0; l < 16; l++)
                        *o++ = dl * (float)((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                    dl = d_all * (float)(scales[is++] - 32);
                    for (int l = 0; l < 16; l++)
                        *o++ = dl * (float)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    m <<= 1;
                }
                q += 32;
            }
        }
    } break;
    case GGML_TYPE_Q4_K: {
        const block_q4_K* x = (const block_q4_K*)vx;
        for (int i = 0; i < n / QK_K; i++) {
            uint8_t sc[8], mn[8];
            KN(unpack_k_scales)(x[i].scales, sc, mn);
            const float d = fp16_to_fp32(x[i].d), dmin = fp16_to_fp32(x[i].dmin);
            const uint8_t* q = x[i].qs;
            float* o = y + i * QK_K;
            for (int j = 0; j < 4; j++) {
                const float d1 = d * sc[2*j],     m1 = dmin * mn[2*j];
                const float d2 = d * sc[2*j + 1], m2 = dmin * mn[2*j + 1];
                for (int l = 0; l < 32; l++) o[l]      = d1 * (float)(q[l] & 0x0F) - m1;
                for (int l = 0; l < 32; l++) o[l + 32] = d2 * (float)(q[l] >> 4)   - m2;
                o += 64; q += 32;
            }
        }
    } break;
    case GGML_TYPE_Q5_K: {
        const block_q5_K* x = (const block_q5_K*)vx;
        for (int i = 0; i < n / QK_K; i++) {
            uint8_t sc[8], mn[8];
            KN(unpack_k_scales)(x[i].scales, sc, mn);
            const float d = fp16_to_fp32(x[i].d), dmin = fp16_to_fp32(x[i].dmin);
            const uint8_t* q  = x[i].qs;
            const uint8_t* qh = x[i].qh;
            float* o = y + i * QK_K;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; j++) {
                const float d1 = d * sc[2*j],     m1 = dmin * mn[2*j];
                const float d2 = d * sc[2*j + 1], m2 = dmin * mn[2*j + 1];
                for (int l = 0; l < 32; l++)
                    o[l]      = d1 * (float)((q[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++)
                    o[l + 32] = d2 * (float)((q[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
                o += 64; q += 32; u1 <<= 2; u2 <<= 2;
            }
        }
    } break;
    case GGML_TYPE_Q6_K: {
        const block_q6_K* x = (const block_q6_K*)vx;
        for (int i = 0; i < n / QK_K; i++) {
            const float d = fp16_to_fp32(x[i].d);
            const uint8_t* ql = x[i].ql;
            const uint8_t* qh = x[i].qh;
            const int8_t*  sc = x[i].scales;
            float* o = y + i * QK_K;
            for (int nn = 0; nn < QK_K; nn += 128) {
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;
                    const int8_t q1 = (int8_t)((int)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    const int8_t q2 = (int8_t)((int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    const int8_t q3 = (int8_t)((int)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32);
                    const int8_t q4 = (int8_t)((int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32);
                    o[l]      = d * sc[is + 0] * q1;
                    o[l + 32] = d * sc[is + 2] * q2;
                    o[l + 64] = d * sc[is + 4] * q3;
                    o[l + 96] = d * sc[is + 6] * q4;
                }
                o += 128; ql += 64; qh += 32; sc += 8;
            }
        }
    } break;
    default:
        memset(y, 0, (size_t)n * sizeof(float));
        break;
    }
}

// ============================================================================
//  Activation math: rmsnorm / softmax / swiglu / scaled accumulate
// ============================================================================
static void KN(vec_scale_add)(float* LLM_RESTRICT acc, const float* LLM_RESTRICT v, float s, int n) {
#if defined(LLM_HAVE_AVX2)
    const __m256 vs = _mm256_set1_ps(s);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vs, _mm256_loadu_ps(v + i), _mm256_loadu_ps(acc + i)));
    for (; i < n; i++) acc[i] += s * v[i];
#elif defined(LLM_HAVE_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(acc + i, vfmaq_n_f32(vld1q_f32(acc + i), vld1q_f32(v + i), s));
    for (; i < n; i++) acc[i] += s * v[i];
#else
    for (int i = 0; i < n; i++) acc[i] += s * v[i];
#endif
}

static void KN(vec_scale_add_f16)(float* LLM_RESTRICT acc, const void* LLM_RESTRICT vv, float s, int n) {
    const ggml_fp16_t* v = (const ggml_fp16_t*)vv;
#if defined(LLM_HAVE_AVX2) && defined(LLM_HAVE_F16C)
    const __m256 vs = _mm256_set1_ps(s);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(v + i)));
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vs, vf, _mm256_loadu_ps(acc + i)));
    }
    for (; i < n; i++) acc[i] += s * fp16_to_fp32(v[i]);
#else
    for (int i = 0; i < n; i++) acc[i] += s * fp16_to_fp32(v[i]);
#endif
}

static void KN(cvt_f32_to_f16)(void* LLM_RESTRICT vdst, const float* LLM_RESTRICT src, int n) {
    ggml_fp16_t* dst = (ggml_fp16_t*)vdst;
#if defined(LLM_HAVE_AVX2) && defined(LLM_HAVE_F16C)
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i*)(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    for (; i < n; i++) dst[i] = fp32_to_fp16(src[i]);
#else
    for (int i = 0; i < n; i++) dst[i] = fp32_to_fp16(src[i]);
#endif
}

static void KN(rmsnorm)(float* LLM_RESTRICT o, const float* LLM_RESTRICT x,
                        const float* LLM_RESTRICT w, int n, float eps) {
    float ss = KN(vec_dot_f32_impl)(n, x, x);
    const float scale = 1.0f / sqrtf(ss / (float)n + eps);
#if defined(LLM_HAVE_AVX2)
    const __m256 vs = _mm256_set1_ps(scale);
    int i = 0;
    if (w) {
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs),
                                                  _mm256_loadu_ps(w + i)));
        for (; i < n; i++) o[i] = x[i] * scale * w[i];
    } else {
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
        for (; i < n; i++) o[i] = x[i] * scale;
    }
#else
    if (w) for (int i = 0; i < n; i++) o[i] = x[i] * scale * w[i];
    else   for (int i = 0; i < n; i++) o[i] = x[i] * scale;
#endif
}

static void KN(softmax)(float* x, int n) {
    if (n <= 0) return;
    float maxv = x[0];
#if defined(LLM_HAVE_AVX2)
    int i = 0;
    if (n >= 8) {
        __m256 vm = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= n; i += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + i));
        LLM_ALIGN(32) float t[8];
        _mm256_store_ps(t, vm);
        maxv = t[0];
        for (int j = 1; j < 8; j++) if (t[j] > maxv) maxv = t[j];
    }
    for (; i < n; i++) if (x[i] > maxv) maxv = x[i];

    __m256 vsum = _mm256_setzero_ps();
    const __m256 vmax = _mm256_set1_ps(maxv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 e = KN(exp256_ps)(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmax));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float sum = KN(hsum_ps)(vsum);
    for (; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }

    const float inv = 1.0f / (sum + 1e-30f);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    for (; i < n; i++) x[i] *= inv;
#else
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    const float inv = 1.0f / (sum + 1e-30f);
    for (int i = 0; i < n; i++) x[i] *= inv;
#endif
}

// NOTE: `o` may alias `g` (in-place SwiGLU), so no restrict on those two.
static void KN(swiglu)(float* o, const float* g, const float* LLM_RESTRICT u, int n) {
#if defined(LLM_HAVE_AVX2)
    const __m256 one = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vg = _mm256_loadu_ps(g + i);
        const __m256 e  = KN(exp256_ps)(_mm256_sub_ps(_mm256_setzero_ps(), vg));
        const __m256 silu = _mm256_div_ps(vg, _mm256_add_ps(one, e));
        _mm256_storeu_ps(o + i, _mm256_mul_ps(silu, _mm256_loadu_ps(u + i)));
    }
    for (; i < n; i++) o[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
#else
    for (int i = 0; i < n; i++) o[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
#endif
}

// ============================================================================
//  Table export
// ============================================================================
const llm_kernel_table* KN(get_table)(void);

const llm_kernel_table* KN(get_table)(void) {
    static llm_kernel_table T;
    static int done = 0;
    if (done) return &T;
    memset(&T, 0, sizeof(T));
    T.name  = LLM_ISA_NAME;
    T.level = LLM_ISA_LEVEL;
    T.quantize_row_q8_1 = KN(quantize_row_q8_1);
    T.quantize_row_q8_K = KN(quantize_row_q8_K);
    T.dequantize_row    = KN(dequantize_row);
    T.vec_dot_f32       = KN(vec_dot_f32_impl);
    T.vec_scale_add     = KN(vec_scale_add);
    T.vec_scale_add_f16 = KN(vec_scale_add_f16);
    T.cvt_f32_to_f16    = KN(cvt_f32_to_f16);
    T.softmax           = KN(softmax);
    T.rmsnorm           = KN(rmsnorm);
    T.swiglu            = KN(swiglu);
    T.vec_dot[GGML_TYPE_F32]    = KN(vec_dot_f32);
    T.vec_dot[GGML_TYPE_F16]    = KN(vec_dot_f16);
    T.vec_dot[GGML_TYPE_BF16]   = KN(vec_dot_bf16);
    T.vec_dot[GGML_TYPE_Q4_0]   = KN(vec_dot_q4_0);
    T.vec_dot[GGML_TYPE_Q4_1]   = KN(vec_dot_q4_1);
    T.vec_dot[GGML_TYPE_Q5_0]   = KN(vec_dot_q5_0);
    T.vec_dot[GGML_TYPE_Q5_1]   = KN(vec_dot_q5_1);
    T.vec_dot[GGML_TYPE_Q8_0]   = KN(vec_dot_q8_0);
    T.vec_dot[GGML_TYPE_Q2_K]   = KN(vec_dot_q2_K);
    T.vec_dot[GGML_TYPE_Q3_K]   = KN(vec_dot_q3_K);
    T.vec_dot[GGML_TYPE_Q4_K]   = KN(vec_dot_q4_K);
    T.vec_dot[GGML_TYPE_Q5_K]   = KN(vec_dot_q5_K);
    T.vec_dot[GGML_TYPE_Q6_K]   = KN(vec_dot_q6_K);
    T.vec_dot[GGML_TYPE_IQ4_NL] = KN(vec_dot_iq4_nl);
    done = 1;
    return &T;
}
