// AVX-512 + VNNI kernels (Ice Lake / Zen 4+). One dpbusd replaces maddubs+madd.
#define KN(x) x##_avx512
#define LLM_ISA_NAME  "AVX512+VNNI"
#define LLM_ISA_LEVEL 3
#include "kernels_impl.h"
