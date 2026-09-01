// ============================================================================
//  kernels.c - Runtime ISA dispatch.
//
//  Probes the CPU with CPUID once and installs the fastest available kernel
//  table. Build flags decide which variants exist:
//     LLM_BUILD_AVX2, LLM_BUILD_AVX512, LLM_BUILD_NEON
// ============================================================================
#include "kernels.h"
#include "platform.h"
#include <stdio.h>
#include <string.h>

const llm_kernel_table* LLMK = NULL;

const llm_kernel_table* get_table_generic(void);
#ifdef LLM_BUILD_AVX2
const llm_kernel_table* get_table_avx2(void);
#endif
#ifdef LLM_BUILD_AVX512
const llm_kernel_table* get_table_avx512(void);
#endif
#ifdef LLM_BUILD_NEON
const llm_kernel_table* get_table_neon(void);
#endif

static char g_available[128] = "generic";

const char* llm_kernels_available(void) { return g_available; }
const char* llm_kernels_isa_name(void)  { return LLMK ? LLMK->name : "uninitialized"; }

void llm_kernels_init(const char* isa_override) {
    const llm_cpu_features cpu = llm_detect_cpu();

    strcpy(g_available, "generic");
#ifdef LLM_BUILD_NEON
    if (cpu.neon) strcat(g_available, ", neon");
#endif
#ifdef LLM_BUILD_AVX2
    if (cpu.avx2 && cpu.fma && cpu.f16c) strcat(g_available, ", avx2");
#endif
#ifdef LLM_BUILD_AVX512
    if (cpu.avx512f && cpu.avx512bw && cpu.avx512vl && cpu.avx512vnni) strcat(g_available, ", avx512vnni");
#endif

    // Explicit override (used by --isa and by the benchmark harness)
    if (isa_override && *isa_override) {
        if (strcmp(isa_override, "generic") == 0) { LLMK = get_table_generic(); return; }
#ifdef LLM_BUILD_NEON
        if (strcmp(isa_override, "neon") == 0 && cpu.neon) { LLMK = get_table_neon(); return; }
#endif
#ifdef LLM_BUILD_AVX2
        if (strcmp(isa_override, "avx2") == 0 && (cpu.avx2 && cpu.fma && cpu.f16c)) { LLMK = get_table_avx2(); return; }
#endif
#ifdef LLM_BUILD_AVX512
        if (strcmp(isa_override, "avx512") == 0 && (cpu.avx512f && cpu.avx512bw && cpu.avx512vl && cpu.avx512vnni)) { LLMK = get_table_avx512(); return; }
#endif
        fprintf(stderr, "[!] ISA '%s' requested but not supported by CPU or not built in; available on this CPU: %s\n", isa_override, g_available);
    }

#ifdef LLM_BUILD_AVX512
    if (cpu.avx512f && cpu.avx512bw && cpu.avx512vl && cpu.avx512vnni) {
        LLMK = get_table_avx512();
        return;
    }
#endif
#ifdef LLM_BUILD_AVX2
    if (cpu.avx2 && cpu.fma && cpu.f16c) {
        LLMK = get_table_avx2();
        return;
    }
#endif
#ifdef LLM_BUILD_NEON
    if (cpu.neon) {
        LLMK = get_table_neon();
        return;
    }
#endif
    LLMK = get_table_generic();
}
