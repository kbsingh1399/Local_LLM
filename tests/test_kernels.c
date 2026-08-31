// ============================================================================
//  tests/test_kernels.c - Validates every quantization kernel against the
//  golden vectors produced by the official `gguf` Python reference
//  implementation (tools/gen_kernel_vectors.py).
//
//  Checks, for every ISA variant compiled into the binary:
//    1. dequantize_row()  == reference, BIT-EXACT
//    2. vec_dot()         == reference dot within int8-activation tolerance
//    3. all ISA variants agree with each other
// ============================================================================
#include "../platform.h"
#include "../kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef struct {
    int type, n;
    uint8_t* raw;
    float* ref;
    float* y;
    double dot;
} Case;

static int n_cases = 0;
static Case cases[512];

static bool load_vectors(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    char magic[4];
    uint32_t cnt;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "KTST", 4) != 0) { fclose(f); return false; }
    if (fread(&cnt, 4, 1, f) != 1) { fclose(f); return false; }
    for (uint32_t i = 0; i < cnt && i < 512; i++) {
        uint32_t hdr[3];
        if (fread(hdr, 4, 3, f) != 3) break;
        Case* c = &cases[n_cases];
        c->type = (int)hdr[0];
        c->n    = (int)hdr[1];
        c->raw  = (uint8_t*)malloc(hdr[2]);
        c->ref  = (float*)malloc((size_t)c->n * 4);
        c->y    = (float*)malloc((size_t)c->n * 4);
        if (fread(c->raw, 1, hdr[2], f) != hdr[2]) break;
        if (fread(c->ref, 4, c->n, f) != (size_t)c->n) break;
        if (fread(c->y,   4, c->n, f) != (size_t)c->n) break;
        if (fread(&c->dot, 8, 1, f) != 1) break;
        n_cases++;
    }
    fclose(f);
    return n_cases > 0;
}

// Per-type aggregated result
typedef struct { int n_rows, n_exact, n_fail; double max_dequant_err, max_dot_err, worst_snr_db; } Agg;
static Agg agg[GGML_TYPE_COUNT];
static double isa_dot[8][512];   // cross-ISA agreement
static double case_l1[512];      // L1 magnitude of each case (error scale)

static int test_isa(const char* isa, int isa_slot) {
    llm_kernels_init(isa);
    memset(agg, 0, sizeof(agg));

    float* deq  = (float*)llm_aligned_alloc(8192 * sizeof(float), 64);
    void*  actq = llm_aligned_alloc(8192 * sizeof(float), 64);

    for (int i = 0; i < n_cases; i++) {
        Case* c = &cases[i];
        enum ggml_type t = (enum ggml_type)c->type;
        Agg* a = &agg[t];
        a->n_rows++;

        // ---- 1. dequantization must be BIT-EXACT vs the reference ----
        memset(deq, 0, (size_t)c->n * 4);
        LLMK->dequantize_row(t, c->raw, deq, c->n);
        int exact = 1;
        double maxerr = 0.0;
        for (int j = 0; j < c->n; j++) {
            if (memcmp(&deq[j], &c->ref[j], 4) != 0) exact = 0;
            double e = fabs((double)deq[j] - (double)c->ref[j]);
            if (e > maxerr) maxerr = e;
        }
        if (exact) a->n_exact++; else a->n_fail++;
        if (maxerr > a->max_dequant_err) a->max_dequant_err = maxerr;

        // ---- 2. quantized dot product ----
        const int fmt = llm_activation_format(t);
        const void* yptr = c->y;
        if (fmt == 1)      { LLMK->quantize_row_q8_1(c->y, actq, c->n); yptr = actq; }
        else if (fmt == 2) { LLMK->quantize_row_q8_K(c->y, actq, c->n); yptr = actq; }

        llm_vec_dot_fn fn = LLMK->vec_dot[t];
        double got = fn ? (double)fn(c->n, c->raw, yptr) : NAN;
        isa_dot[isa_slot][i] = got;

        // Error normalised by the L1 magnitude of the products: this is the
        // meaningful scale, because sum(ref*y) itself can cancel to ~0.
        double l1 = 0.0;
        for (int j = 0; j < c->n; j++) l1 += fabs((double)c->ref[j] * (double)c->y[j]);
        double err = fabs(got - c->dot);
        case_l1[i] = l1;
        double rel = l1 > 0 ? err / l1 : err;
        double snr = 20.0 * log10((fabs(c->dot) + 1e-30) / (err + 1e-30));
        if (rel > a->max_dot_err) a->max_dot_err = rel;
        if (a->n_rows == 1 || snr < a->worst_snr_db) a->worst_snr_db = snr;

        // float paths must be ~machine precision, int8-activation paths get
        // the ~0.4%/sqrt(n) noise floor of 8-bit activation quantization
        double tol = (fmt == 0) ? 1e-6 : 3e-3;
        if (!(rel < tol) || isnan(got)) a->n_fail++;
    }
    llm_aligned_free(deq);
    llm_aligned_free(actq);

    printf("\n=== ISA: %-16s ===\n", LLMK->name);
    printf("  %-8s %5s  %-16s  %-16s  %s\n", "type", "rows", "dequant maxerr", "dot err (rel L1)", "verdict");
    int failures = 0;
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        Agg* a = &agg[t];
        if (!a->n_rows) continue;
        failures += a->n_fail;
        printf("  %-8s %5d  %-16s  %-16.3g  %s\n", ggml_type_name((enum ggml_type)t), a->n_rows,
               a->max_dequant_err == 0.0 ? "0 (BIT-EXACT)" : "MISMATCH",
               a->max_dot_err, a->n_fail == 0 ? "PASS" : "FAIL");
    }
    return failures;
}

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : "tests/kernel_vectors.bin";
    if (!load_vectors(path)) {
        fprintf(stderr, "[!] failed to load %s - run: python tools/gen_kernel_vectors.py %s\n", path, path);
        return 2;
    }
    printf("Loaded %d golden vectors from %s\n", n_cases, path);

    int total = 0;
    const char* isas[4]; int n_isa = 0;
    isas[n_isa++] = "generic";
    llm_kernels_init(NULL);
    const char* avail = llm_kernels_available();
    if (strstr(avail, "avx2"))   isas[n_isa++] = "avx2";
    if (strstr(avail, "avx512")) isas[n_isa++] = "avx512";
    if (strstr(avail, "neon"))   isas[n_isa++] = "neon";

    for (int i = 0; i < n_isa; i++) total += test_isa(isas[i], i);

    // ---- 3. every ISA variant must agree with the generic reference ----
    double max_disagree = 0.0;
    for (int i = 1; i < n_isa; i++)
        for (int c = 0; c < n_cases; c++) {
            double a = isa_dot[0][c], b = isa_dot[i][c];
            double d = fabs(a - b) / (case_l1[c] > 0 ? case_l1[c] : 1.0);
            if (d > max_disagree) max_disagree = d;
        }
    printf("\nCross-ISA agreement (generic vs SIMD): max delta %.3g of L1  ->  %s\n",
           max_disagree, max_disagree < 1e-3 ? "MATCH (fp32 rounding only)" : "DIVERGENT");
    if (max_disagree >= 1e-3) total++;

    printf("\n%s: %d failures across %d ISA variant(s)\n",
           total == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", total, n_isa);
    return total == 0 ? 0 : 1;
}
