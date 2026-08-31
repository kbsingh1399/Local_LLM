// Portable C fallback kernels (any CPU, any OS, no SIMD required).
#define KN(x) x##_generic
#define LLM_ISA_NAME  "generic-C"
#define LLM_ISA_LEVEL 0
#include "kernels_impl.h"
