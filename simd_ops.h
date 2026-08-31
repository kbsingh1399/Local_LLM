#ifndef SIMD_OPS_H
#define SIMD_OPS_H

#include <math.h>
#include <immintrin.h>
#include "gguf_types.h"

#ifdef _MSC_VER
#define ALIGNED_ATTR(x) __declspec(align(x))
#else
#define ALIGNED_ATTR(x) __attribute__((aligned(x)))
#endif

// Horizontal sum of 8 floats in __m256
static inline float hsum256_ps(__m256 v) {
    // [v0+v4, v1+v5, v2+v6, v3+v7]
    __m128 vlow  = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(vlow, vhigh);
    // [s0+s2, s1+s3, ...]
    __m128 shuf = _mm_movehl_ps(sum128, sum128);
    __m128 sum64 = _mm_add_ps(sum128, shuf);
    // [s0+s1, ...]
    __m128 shuf2 = _mm_shuffle_ps(sum64, sum64, 1);
    __m128 sum32 = _mm_add_ss(sum64, shuf2);
    return _mm_cvtss_f32(sum32);
}

// Vectorized RMSNorm: out = (x / sqrt(mean(x^2) + eps)) * weight
static inline void rmsnorm_avx2(float* out, const float* x, const float* weight, int size, float eps) {
    int i = 0;
    __m256 sum_sq_vec = _mm256_setzero_ps();

    for (; i <= size - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        sum_sq_vec = _mm256_fmadd_ps(vx, vx, sum_sq_vec);
    }
    float sum_sq = hsum256_ps(sum_sq_vec);
    for (; i < size; i++) {
        sum_sq += x[i] * x[i];
    }

    float scale = 1.0f / sqrtf((sum_sq / (float)size) + eps);
    __m256 vscale = _mm256_set1_ps(scale);

    i = 0;
    if (weight) {
        for (; i <= size - 8; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(weight + i);
            __m256 vres = _mm256_mul_ps(_mm256_mul_ps(vx, vscale), vw);
            _mm256_storeu_ps(out + i, vres);
        }
        for (; i < size; i++) {
            out[i] = (x[i] * scale) * weight[i];
        }
    } else {
        for (; i <= size - 8; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vres = _mm256_mul_ps(vx, vscale);
            _mm256_storeu_ps(out + i, vres);
        }
        for (; i < size; i++) {
            out[i] = x[i] * scale;
        }
    }
}

// Vectorized Softmax: in-place or out-of-place
static inline void softmax_avx2(float* x, int size) {
    // Find max value
    float max_val = x[0];
    int i = 0;
    __m256 vmax = _mm256_set1_ps(max_val);
    for (; i <= size - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vmax = _mm256_max_ps(vmax, vx);
    }
    max_val = hsum256_ps(vmax); // reduce properly
    float m_tmp[8];
    _mm256_storeu_ps(m_tmp, vmax);
    max_val = m_tmp[0];
    for (int j = 1; j < 8; j++) {
        if (m_tmp[j] > max_val) max_val = m_tmp[j];
    }
    for (; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }

    // Compute exp(x - max) and sum
    float sum = 0.0f;
    for (i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    // Normalize
    float inv_sum = 1.0f / (sum + 1e-15f);
    __m256 vinv = _mm256_set1_ps(inv_sum);
    i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(vx, vinv));
    }
    for (; i < size; i++) {
        x[i] *= inv_sum;
    }
}

// Vectorized SwiGLU / SiLU: out[i] = (x_gate[i] / (1 + exp(-x_gate[i]))) * x_up[i]
static inline void swiglu_avx2(float* out, const float* gate, const float* up, int size) {
    for (int i = 0; i < size; i++) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

// Vectorized RoPE (Rotary Position Embedding) for Head Dim (GGML standard adjacent pairs)
static inline void rope_avx2(float* q, float* k, int n_heads, int n_kv_heads, int head_dim, int pos, float freq_base) {
    int half_dim = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float* v = q + h * head_dim;
        for (int i = 0; i < half_dim; i++) {
            float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
            float theta = (float)pos * freq;
            float cos_t = cosf(theta);
            float sin_t = sinf(theta);

            float v0 = v[2 * i];
            float v1 = v[2 * i + 1];
            v[2 * i]     = v0 * cos_t - v1 * sin_t;
            v[2 * i + 1] = v0 * sin_t + v1 * cos_t;
        }
    }

    if (k && n_kv_heads > 0) {
        for (int h = 0; h < n_kv_heads; h++) {
            float* v = k + h * head_dim;
            for (int i = 0; i < half_dim; i++) {
                float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
                float theta = (float)pos * freq;
                float cos_t = cosf(theta);
                float sin_t = sinf(theta);

                float v0 = v[2 * i];
                float v1 = v[2 * i + 1];
                v[2 * i]     = v0 * cos_t - v1 * sin_t;
                v[2 * i + 1] = v0 * sin_t + v1 * cos_t;
            }
        }
    }
}

// Dot product: float vector * float vector (AVX2 FMA)
static inline float vec_dot_f32(const float* a, const float* b, int n) {
    int i = 0;
    __m256 sum = _mm256_setzero_ps();
    for (; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        sum = _mm256_fmadd_ps(va, vb, sum);
    }
    float total = hsum256_ps(sum);
    for (; i < n; i++) {
        total += a[i] * b[i];
    }
    return total;
}

// Dot product: Q4_0 quantized row * float vector (AVX2 FMA)
// In Q4_0, 32 elements per block: d (fp16), 16 bytes qs.
// Nibbles are signed: val = ((qs[i] & 0x0F) - 8) * d, ((qs[i] >> 4) - 8) * d
static inline float vec_dot_q4_0_f32(const block_q4_0* bx, const float* y, int n) {
    const int nb = n / 32;
    __m256 sum_acc = _mm256_setzero_ps();

    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32(bx[b].d);
        __m256 vd = _mm256_set1_ps(d);
        const uint8_t* qs = bx[b].qs;
        const float* py = y + b * 32;

        // Unpack 16 bytes into 32 float values
        // First 16 elements (low nibbles)
        float fval[32];
        for (int i = 0; i < 16; i++) {
            uint8_t byte = qs[i];
            int8_t v0 = (int8_t)(byte & 0x0F) - 8;
            int8_t v1 = (int8_t)(byte >> 4) - 8;
            fval[i]      = (float)v0;
            fval[i + 16] = (float)v1;
        }

        __m256 v0 = _mm256_loadu_ps(fval + 0);
        __m256 y0 = _mm256_loadu_ps(py + 0);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v0, vd), y0, sum_acc);

        __m256 v1 = _mm256_loadu_ps(fval + 8);
        __m256 y1 = _mm256_loadu_ps(py + 8);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v1, vd), y1, sum_acc);

        __m256 v2 = _mm256_loadu_ps(fval + 16);
        __m256 y2 = _mm256_loadu_ps(py + 16);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v2, vd), y2, sum_acc);

        __m256 v3 = _mm256_loadu_ps(fval + 24);
        __m256 y3 = _mm256_loadu_ps(py + 24);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v3, vd), y3, sum_acc);
    }

    return hsum256_ps(sum_acc);
}

// Dot product: Q8_0 quantized row * float vector (AVX2 FMA)
// In Q8_0, 32 elements per block: d (fp16), 32 int8 qs. val = qs[i] * d
static inline float vec_dot_q8_0_f32(const block_q8_0* bx, const float* y, int n) {
    const int nb = n / 32;
    __m256 sum_acc = _mm256_setzero_ps();

    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32(bx[b].d);
        __m256 vd = _mm256_set1_ps(d);
        const int8_t* qs = bx[b].qs;
        const float* py = y + b * 32;

        float fval[32];
        for (int i = 0; i < 32; i++) {
            fval[i] = (float)qs[i];
        }

        __m256 v0 = _mm256_loadu_ps(fval + 0);
        __m256 y0 = _mm256_loadu_ps(py + 0);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v0, vd), y0, sum_acc);

        __m256 v1 = _mm256_loadu_ps(fval + 8);
        __m256 y1 = _mm256_loadu_ps(py + 8);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v1, vd), y1, sum_acc);

        __m256 v2 = _mm256_loadu_ps(fval + 16);
        __m256 y2 = _mm256_loadu_ps(py + 16);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v2, vd), y2, sum_acc);

        __m256 v3 = _mm256_loadu_ps(fval + 24);
        __m256 y3 = _mm256_loadu_ps(py + 24);
        sum_acc = _mm256_fmadd_ps(_mm256_mul_ps(v3, vd), y3, sum_acc);
    }

    return hsum256_ps(sum_acc);
}

// Dot product: FP16 row * float vector
static inline float vec_dot_f16_f32(const ggml_fp16_t* bx, const float* y, int n) {
    int i = 0;
    __m256 sum_acc = _mm256_setzero_ps();
    for (; i <= n - 8; i += 8) {
        float fval[8];
        for (int j = 0; j < 8; j++) {
            fval[j] = fp16_to_fp32(bx[i + j]);
        }
        __m256 vx = _mm256_loadu_ps(fval);
        __m256 vy = _mm256_loadu_ps(y + i);
        sum_acc = _mm256_fmadd_ps(vx, vy, sum_acc);
    }
    float total = hsum256_ps(sum_acc);
    for (; i < n; i++) {
        total += fp16_to_fp32(bx[i]) * y[i];
    }
    return total;
}

// Dequantize row to float buffer
static inline void dequantize_row_q4_0(float* dst, const block_q4_0* src, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32(src[b].d);
        const uint8_t* qs = src[b].qs;
        float* pd = dst + b * 32;
        for (int i = 0; i < 16; i++) {
            uint8_t byte = qs[i];
            int8_t v0 = (int8_t)(byte & 0x0F) - 8;
            int8_t v1 = (int8_t)(byte >> 4) - 8;
            pd[i]      = (float)v0 * d;
            pd[i + 16] = (float)v1 * d;
        }
    }
}

static inline void dequantize_row_q8_0(float* dst, const block_q8_0* src, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32(src[b].d);
        const int8_t* qs = src[b].qs;
        float* pd = dst + b * 32;
        for (int i = 0; i < 32; i++) {
            pd[i] = (float)qs[i] * d;
        }
    }
}

static inline void dequantize_row_f16(float* dst, const ggml_fp16_t* src, int n) {
    for (int i = 0; i < n; i++) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

// Dequantize row Q4_K
static inline void dequantize_row_q4_K(float* dst, const block_q4_K* src, int n) {
    int nb = n / 256;
    for (int b = 0; b < nb; b++) {
        const block_q4_K* sb = &src[b];
        float d = fp16_to_fp32(sb->d);
        float dmin = fp16_to_fp32(sb->dmin);
        const uint8_t* scales = sb->scales;
        const uint8_t* qs = sb->qs;
        float* pd = dst + b * 256;

        // Unpack scales & mins for 8 sub-blocks of 32
        uint8_t sc[8];
        uint8_t m[8];
        for (int j = 0; j < 4; j++) {
            sc[j]     = scales[j] & 63;
            m[j]      = scales[j + 4] & 63;
            sc[j + 4] = ((scales[j + 8] & 0x0F) | ((scales[j] >> 6) << 4)) & 63;
            m[j + 4]  = (((scales[j + 8] >> 4) & 0x0F) | ((scales[j + 4] >> 6) << 4)) & 63;
        }

        for (int sb_idx = 0; sb_idx < 8; sb_idx++) {
            float d_sub = d * (float)sc[sb_idx];
            float m_sub = dmin * (float)m[sb_idx];
            const uint8_t* sub_qs = qs + sb_idx * 16;
            float* sub_pd = pd + sb_idx * 32;

            for (int i = 0; i < 16; i++) {
                uint8_t byte = sub_qs[i];
                sub_pd[i]      = (float)(byte & 0x0F) * d_sub - m_sub;
                sub_pd[i + 16] = (float)(byte >> 4) * d_sub - m_sub;
            }
        }
    }
}

// General Dot Product Dispatcher for a row of type GGML_TYPE_*
static inline float vec_dot_dispatch(enum ggml_type type, const void* row_ptr, const float* vec, int n) {
    switch (type) {
        case GGML_TYPE_F32:
            return vec_dot_f32((const float*)row_ptr, vec, n);
        case GGML_TYPE_F16:
            return vec_dot_f16_f32((const ggml_fp16_t*)row_ptr, vec, n);
        case GGML_TYPE_Q4_0:
            return vec_dot_q4_0_f32((const block_q4_0*)row_ptr, vec, n);
        case GGML_TYPE_Q8_0:
            return vec_dot_q8_0_f32((const block_q8_0*)row_ptr, vec, n);
        case GGML_TYPE_Q4_K: {
            // Stack allocate buffer for 256 or dynamic
            float buf[4096];
            if (n <= 4096) {
                dequantize_row_q4_K(buf, (const block_q4_K*)row_ptr, n);
                return vec_dot_f32(buf, vec, n);
            } else {
                float sum = 0.0f;
                int nb = n / 256;
                for (int b = 0; b < nb; b++) {
                    float sub_buf[256];
                    dequantize_row_q4_K(sub_buf, ((const block_q4_K*)row_ptr) + b, 256);
                    sum += vec_dot_f32(sub_buf, vec + b * 256, 256);
                }
                return sum;
            }
        }
        default:
            return 0.0f;
    }
}

#endif // SIMD_OPS_H
