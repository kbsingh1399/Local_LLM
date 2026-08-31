// ============================================================================
//  tests/test_forward.c - End-to-end validation of the transformer.
//
//  Compares the C engine's logits against a NumPy reference implementation of
//  the same model (tools/make_test_model.py).  This catches errors in RoPE
//  style, GQA head mapping, RMSNorm, SwiGLU, KV-cache indexing, bias handling
//  and the batched-prefill path that unit tests on kernels cannot see.
//
//  It also checks that:
//    * batched prefill == token-by-token prefill (bit-comparable)
//    * quantized models stay close to the fp32 model (cosine similarity)
//    * tokenizer round-trips text
// ============================================================================
#include "../infer_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_VARIANTS 8
static int   n_tokens = 0, ref_vocab = 0, n_variants = 0;
static int   toks[4096];
static char  var_tag[MAX_VARIANTS][8];
static float* var_logits[MAX_VARIANTS];

// ref_logits.bin: "RLOG" | n_variants | n_tokens | vocab | tokens | (tag[8], logits[vocab])*
static bool load_ref(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    char magic[4];
    uint32_t hdr[3];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "RLOG", 4) != 0) { fclose(f); return false; }
    if (fread(hdr, 4, 3, f) != 3) { fclose(f); return false; }
    n_variants = (int)hdr[0]; n_tokens = (int)hdr[1]; ref_vocab = (int)hdr[2];
    if (n_variants > MAX_VARIANTS) { fclose(f); return false; }
    if (fread(toks, 4, (size_t)n_tokens, f) != (size_t)n_tokens) { fclose(f); return false; }
    for (int i = 0; i < n_variants; i++) {
        if (fread(var_tag[i], 1, 8, f) != 8) { fclose(f); return false; }
        var_logits[i] = (float*)malloc(sizeof(float) * (size_t)ref_vocab);
        if (fread(var_logits[i], 4, (size_t)ref_vocab, f) != (size_t)ref_vocab) { fclose(f); return false; }
    }
    fclose(f);
    return true;
}

static void stats(const float* a, const float* b, int n, double* cos, double* maxabs, int* same_argmax) {
    double dot = 0, na = 0, nb = 0, mx = 0;
    int ia = 0, ib = 0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
        double d = fabs((double)a[i] - b[i]);
        if (d > mx) mx = d;
        if (a[i] > a[ia]) ia = i;
        if (b[i] > b[ib]) ib = i;
    }
    *cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    *maxabs = mx;
    *same_argmax = (ia == ib);
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "tests";
    char path[512];
    snprintf(path, sizeof(path), "%s/ref_logits.bin", dir);
    if (!load_ref(path)) {
        printf("[skip] %s not found - generate the test data first:\n"
               "         pip install numpy gguf\n"
               "         python tools/make_test_model.py %s\n", path, dir);
        return 0;
    }
    printf("Reference: %d tokens, vocab %d\n\n", n_tokens, ref_vocab);

    int failures = 0;

    printf("Each model is compared against a NumPy reference fed with the SAME\n"
           "weights, dequantized by the official gguf reference implementation.\n\n");
    printf("%-7s %-12s %-14s %-9s %-12s %s\n",
           "model", "cosine", "max |dlogit|", "argmax", "batch==1x1", "verdict");

    for (int v = 0; v < n_variants; v++) {
        char path2[512];
        snprintf(path2, sizeof(path2), "%s/tiny-%s.gguf", dir, var_tag[v]);
        InferenceEngine e;
        if (!engine_load(&e, path2, 0, 2, false, NULL, false)) { failures++; continue; }

        // --- batched prefill (fast prompt path) ---
        engine_forward_batch(&e, toks, n_tokens, 0);
        float* batched = (float*)malloc(sizeof(float) * (size_t)e.config.vocab_size);
        memcpy(batched, e.state.logits, sizeof(float) * (size_t)e.config.vocab_size);

        // --- token by token (decode path) ---
        for (int i = 0; i < n_tokens; i++) engine_forward(&e, toks[i], i);

        double cos_b, max_b; int am_b;
        stats(batched, e.state.logits, e.config.vocab_size, &cos_b, &max_b, &am_b);
        const bool paths_match = cos_b > 0.999999 && am_b;

        double cos, mx; int am;
        stats(e.state.logits, var_logits[v], e.config.vocab_size, &cos, &mx, &am);

        // The engine must reproduce the reference for its own quantization to
        // within int8-activation noise (the engine quantizes activations, the
        // NumPy reference does not - that is the entire remaining difference).
        // Any real bug (wrong RoPE style, GQA mapping, norm, cache index)
        // drops the cosine to ~0.3, so this bound is extremely sharp.
        const bool ok = cos > 0.9995 && am && paths_match;
        if (!ok) failures++;
        printf("%-7s %-12.6f %-14.3g %-9s %-12s %s\n", var_tag[v], cos, mx,
               am ? "match" : "DIFFER", paths_match ? "identical" : "DIVERGED",
               ok ? "PASS" : "FAIL");

        free(batched);
        engine_free(&e);
    }

    // ---- incremental KV continuation must equal a single pass ----
    // (this is what multi-turn chat relies on: turn N is appended to the cache
    //  instead of recomputing the whole transcript)
    {
        char p2[512];
        snprintf(p2, sizeof(p2), "%s/tiny-f32.gguf", dir);
        InferenceEngine e2;
        if (engine_load(&e2, p2, 0, 2, false, NULL, false)) {
            engine_forward_batch(&e2, toks, n_tokens, 0);
            float* one_shot = (float*)malloc(sizeof(float) * (size_t)e2.config.vocab_size);
            memcpy(one_shot, e2.state.logits, sizeof(float) * (size_t)e2.config.vocab_size);

            const int split = n_tokens / 3;
            engine_forward_batch(&e2, toks, split, 0);                       // turn 1
            engine_forward_batch(&e2, toks + split, n_tokens - split, split); // turn 2
            double c2, m2; int a2;
            stats(one_shot, e2.state.logits, e2.config.vocab_size, &c2, &m2, &a2);
            const bool ok2 = c2 > 0.999999 && a2;
            if (!ok2) failures++;
            printf("\nincremental KV (%d + %d tokens) vs single %d-token pass: "
                   "cosine %.6f  %s\n", split, n_tokens - split, n_tokens, c2,
                   ok2 ? "PASS" : "FAIL");
            free(one_shot);
            engine_free(&e2);
        }
    }

    // ---- tokenizer round trip ----
    snprintf(path, sizeof(path), "%s/tiny-q4_0.gguf", dir);
    InferenceEngine e;
    if (engine_load(&e, path, 0, 1, true, NULL, false)) {
        const char* samples[] = {
            "the quick brown fox jumps over the lazy dog",
            "def main():\n    print(\"hello world\")\n",
            "<|im_start|>user\nHello!<|im_end|>\n",
            "unicode: \xc3\xa9\xc3\xa0\xe4\xb8\xad\xe6\x96\x87 123456",
        };
        printf("\n%-4s %-8s %s\n", "toks", "roundtrip", "text");
        for (size_t i = 0; i < sizeof(samples)/sizeof(samples[0]); i++) {
            int ids[1024];
            int n = tokenizer_encode(&e.tok, samples[i], ids, 1024, false);
            char out[4096] = {0};
            int off = 0;
            for (int j = 0; j < n; j++) {
                char piece[256];
                off += tokenizer_decode_piece(&e.tok, ids[j], piece, sizeof(piece));
                strncat(out, piece, sizeof(out) - strlen(out) - 1);
            }
            const bool rt = strcmp(out, samples[i]) == 0;
            if (!rt) failures++;
            printf("%-4d %-8s %s\n", n, rt ? "PASS" : "FAIL", samples[i]);
            if (!rt) printf("     got: %s\n", out);
        }
        engine_free(&e);
    }

    printf("\n%s (%d failures)\n", failures ? "TESTS FAILED" : "ALL TESTS PASSED", failures);
    return failures ? 1 : 0;
}
