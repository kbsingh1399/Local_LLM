# ============================================================================
#  Bare-metal LLM inference engine - one-command build
#
#    make            release build      -> build/infer_engine
#    make test       build + run the full validation suite
#    make bench      kernel microbenchmark
#    make debug      -O0 -g -fsanitize=address,undefined
#    make cuda       optional CUDA offload build (needs nvcc)
#    make clean
#
#  No external dependencies: libc + libm + pthreads only.
#  ISA variants are compiled into the same binary and selected at runtime by
#  CPUID, so one binary runs everywhere from a 2010 Core 2 to a Zen 5.
# ============================================================================

CC      ?= gcc
BUILD   ?= build
TARGET  ?= $(BUILD)/infer_engine

UNAME_S := $(shell uname -s 2>/dev/null || echo Windows)
UNAME_M := $(shell uname -m 2>/dev/null || echo x86_64)

CFLAGS  ?= -O3 -std=gnu11 -Wall -Wextra -fno-math-errno -funroll-loops
LDFLAGS ?= -lm

ifneq (,$(findstring MINGW,$(UNAME_S)))
  EXE := .exe
else ifneq (,$(findstring Windows,$(UNAME_S)))
  EXE := .exe
else
  EXE :=
  LDFLAGS += -lpthread
endif

# ---- ISA detection --------------------------------------------------------
ISA_OBJS := $(BUILD)/kernels_generic.o
ISA_DEFS :=

ifneq (,$(filter x86_64 amd64 i686 i386,$(UNAME_M)))
  ISA_DEFS += -DLLM_BUILD_AVX2
  ISA_OBJS += $(BUILD)/kernels_avx2.o
  # AVX-512 needs a compiler that knows the VNNI intrinsics
  HAVE_AVX512 := $(shell echo 'int main(){return 0;}' | $(CC) -mavx512f -mavx512bw -mavx512vl -mavx512vnni -x c - -o /dev/null 2>/dev/null && echo 1)
  ifeq ($(HAVE_AVX512),1)
    ISA_DEFS += -DLLM_BUILD_AVX512
    ISA_OBJS += $(BUILD)/kernels_avx512.o
  endif
endif

ifneq (,$(filter aarch64 arm64 armv8l,$(UNAME_M)))
  ISA_DEFS += -DLLM_BUILD_NEON
  ISA_OBJS += $(BUILD)/kernels_neon.o
endif

CFLAGS += $(ISA_DEFS)

CORE_OBJS := $(BUILD)/infer_engine.o $(BUILD)/kernels.o
MAIN_OBJS := $(BUILD)/main.o
OBJS      := $(CORE_OBJS) $(MAIN_OBJS) $(ISA_OBJS)

HEADERS := platform.h gguf_types.h kernels.h kernels_impl.h infer_engine.h threadpool.h

.PHONY: all test bench debug clean cuda install help

all: $(TARGET)$(EXE)

$(BUILD):
	@mkdir -p $(BUILD)

$(TARGET)$(EXE): $(OBJS) | $(BUILD)
	$(CC) $(OBJS) -o $@ $(LDFLAGS)
	@echo ""
	@echo "  built $@  [$(UNAME_S)/$(UNAME_M)]"
	@echo "  run:  $@ -m model.gguf"
	@echo ""

# ---- per-ISA translation units --------------------------------------------
$(BUILD)/kernels_generic.o: kernels_generic.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/kernels_avx2.o: kernels_avx2.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -mavx2 -mfma -mf16c -c $< -o $@

$(BUILD)/kernels_avx512.o: kernels_avx512.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512vl -mavx512vnni -c $< -o $@

$(BUILD)/kernels_neon.o: kernels_neon.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -march=armv8.2-a+dotprod+fp16 -c $< -o $@

$(BUILD)/%.o: %.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

# ---- tests ----------------------------------------------------------------
$(BUILD)/test_kernels$(EXE): tests/test_kernels.c $(CORE_OBJS) $(ISA_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) $< $(BUILD)/kernels.o $(ISA_OBJS) -o $@ $(LDFLAGS)

$(BUILD)/test_forward$(EXE): tests/test_forward.c $(CORE_OBJS) $(ISA_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) $< $(CORE_OBJS) $(ISA_OBJS) -o $@ $(LDFLAGS)

test: $(BUILD)/test_kernels$(EXE) $(BUILD)/test_forward$(EXE)
	@echo ""
	@echo "=== 1/2  kernel golden vectors (vs the official gguf reference) ==="
	./$(BUILD)/test_kernels$(EXE) tests/kernel_vectors.bin
	@echo ""
	@echo "=== 2/2  end-to-end forward pass (vs a NumPy reference model) ==="
	./$(BUILD)/test_forward$(EXE) tests

bench: $(TARGET)$(EXE)
	./$(TARGET)$(EXE) --bench-kernels

debug: CFLAGS := -O0 -g3 -std=gnu11 -Wall -Wextra -fsanitize=address,undefined $(ISA_DEFS)
debug: LDFLAGS += -fsanitize=address,undefined
debug: clean $(TARGET)$(EXE)

# ---- optional CUDA offload -------------------------------------------------
cuda: $(OBJS)
	nvcc -O3 -arch=sm_75 -c infer_engine_cuda.cu -o $(BUILD)/cuda.o
	$(CC) $(OBJS) $(BUILD)/cuda.o -o $(TARGET)-cuda$(EXE) $(LDFLAGS) -lcudart

install: $(TARGET)$(EXE)
	install -m 755 $(TARGET)$(EXE) /usr/local/bin/infer_engine

clean:
	rm -rf $(BUILD)

help:
	@echo "make | make test | make bench | make debug | make cuda | make clean"
