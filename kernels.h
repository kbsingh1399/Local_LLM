// ============================================================================
//  kernels.h - Public interface of the quantized kernel library.
//
//  The same source (kernels_impl.h) is compiled several times, once per
//  instruction-set level (generic / AVX2+FMA+F16C / AVX-512+VNNI / NEON).
//  llm_kernels_init() probes the CPU at runtime and installs the fastest
//  table, so ONE binary runs on a 2012 laptop and a 2025 Xeon at full speed.
// ============================================================================
#ifndef KERNELS_H
#define KERNELS_H

#include "gguf_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef float (*llm_vec_dot_fn)(int n, const void* LLM_RESTRICT vx, const void* LLM_RESTRICT vy);

typedef struct {
    const char* name;                     // ISA name, e.g. "AVX2+FMA"
    int         level;                    // 0 generic, 1 neon, 2 avx2, 3 avx512-vnni
    // Activation quantizers
    void (*quantize_row_q8_1)(const float* LLM_RESTRICT x, void* LLM_RESTRICT y, int n);
    void (*quantize_row_q8_K)(const float* LLM_RESTRICT x, void* LLM_RESTRICT y, int n);
    // Dot products: weights row (vx, quantized) x activation (vy, quantized/float)
    llm_vec_dot_fn vec_dot[GGML_TYPE_COUNT];
    // Dequantizers (used for embeddings and unsupported-in-dot paths)
    void (*dequantize_row)(enum ggml_type t, const void* LLM_RESTRICT x, float* LLM_RESTRICT y, int n);
    // Float32 helpers
    float (*vec_dot_f32)(int n, const float* a, const float* b);
    void  (*vec_scale_add)(float* LLM_RESTRICT acc, const float* LLM_RESTRICT v, float s, int n);
    // fp16 KV-cache helpers: acc += s * fp16row, and fp32 -> fp16 store
    void  (*vec_scale_add_f16)(float* LLM_RESTRICT acc, const void* LLM_RESTRICT v, float s, int n);
    void  (*cvt_f32_to_f16)(void* LLM_RESTRICT dst, const float* LLM_RESTRICT src, int n);
    void  (*softmax)(float* x, int n);
    void  (*rmsnorm)(float* LLM_RESTRICT o, const float* LLM_RESTRICT x, const float* LLM_RESTRICT w, int n, float eps);
    void  (*swiglu)(float* o, const float* gate, const float* LLM_RESTRICT up, int n);
} llm_kernel_table;

// The active table (never NULL after llm_kernels_init()).
extern const llm_kernel_table* LLMK;

// isa_override: NULL = auto-detect, else "generic" | "avx2" | "avx512" | "neon"
void        llm_kernels_init(const char* isa_override);
const char* llm_kernels_isa_name(void);
const char* llm_kernels_available(void);   // e.g. "generic, avx2, avx512vnni"

// Which activation format a weight type consumes in vec_dot.
//  0 = raw float32, 1 = block_q8_1 (32), 2 = block_q8_K (256)
static inline int llm_activation_format(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: return 0;
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_NL: return 1;
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: return 2;
        default: return 0;
    }
}

#ifdef __cplusplus
}
#endif
#endif // KERNELS_H
