// AVX2 + FMA + F16C kernels (Haswell 2013+, Zen 1+). Built with -mavx2 -mfma -mf16c.
#define KN(x) x##_avx2
#define LLM_ISA_NAME  "AVX2+FMA+F16C"
#define LLM_ISA_LEVEL 2
#include "kernels_impl.h"
