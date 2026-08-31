// ARM64 NEON kernels (Apple Silicon, Snapdragon, Raspberry Pi 4/5).
#define KN(x) x##_neon
#define LLM_ISA_NAME  "ARM64-NEON"
#define LLM_ISA_LEVEL 1
#include "kernels_impl.h"
