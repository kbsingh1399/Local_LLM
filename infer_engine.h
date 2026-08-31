// ============================================================================
//  infer_engine.h - Public API of the bare-metal transformer runtime.
//
//  Portable: Windows / Linux / macOS, x86-64 (AVX2/AVX-512) and ARM64 (NEON).
//  Zero-copy: every weight tensor is read straight out of the mmap'ed GGUF.
// ============================================================================
#ifndef INFER_ENGINE_H
#define INFER_ENGINE_H

#include "platform.h"
#include "gguf_types.h"
#include "kernels.h"
#include "threadpool.h"

#define MAX_NAME_LEN   192
#define MAX_TENSORS    8192
#define MAX_KV_PAIRS   2048
#define TENSOR_HASH    16384
#define TOKEN_HASH     (1 << 19)
#define MERGE_HASH     (1 << 19)
#define MAX_PREFILL_BATCH 64

// ---------------------------------------------------------------------------
// GGUF plumbing
// ---------------------------------------------------------------------------
typedef struct { const char* p; uint32_t n; } gstr;   // slice into the mmap

typedef struct {
    gstr           key;
    enum gguf_type type;
    enum gguf_type arr_type;   // valid when type == ARRAY
    uint64_t       arr_len;
    const uint8_t* val;        // pointer to the raw value inside the mmap
} GGUFKV;

typedef struct {
    char           name[MAX_NAME_LEN];
    uint32_t       n_dims;
    uint64_t       ne[4];
    enum ggml_type type;
    uint64_t       offset;
    const void*    data;       // direct pointer into the mapped file
    size_t         nbytes;
    int            hnext;      // hash chain
} GGUFTensor;

// ---------------------------------------------------------------------------
// Model configuration
// ---------------------------------------------------------------------------
typedef enum { ROPE_NORM = 0, ROPE_NEOX = 1 } rope_type_t;

typedef struct {
    char  arch[64];
    char  name[128];
    int   dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim;
    int   vocab_size, seq_len, train_ctx;
    float norm_eps, rope_freq_base, rope_freq_scale;
    int   rope_dims;
    rope_type_t rope_type;
    bool  use_qkv_bias;
    float logit_scale;          // gemma-style, 1.0 for llama/qwen
} Config;

typedef struct {
    const GGUFTensor *attn_norm, *wq, *wk, *wv, *wo, *bq, *bk, *bv;
    const GGUFTensor *ffn_norm, *w_gate, *w_up, *w_down;
} LayerWeights;

typedef struct {
    const GGUFTensor* token_embd;
    const GGUFTensor* output_norm;
    const GGUFTensor* output;
    LayerWeights*     layers;
} TransformerWeights;

// ---------------------------------------------------------------------------
// Run state
// ---------------------------------------------------------------------------
typedef struct {
    float *x, *xb, *xb2;        // [B][dim]
    float *hb, *hb2;            // [B][hidden]
    float *q;                   // [B][n_heads*head_dim]
    float *k, *v;               // [B][kv_dim]
    float *att;                 // [n_heads][seq_len]
    float *logits;              // [vocab]
    void  *actq;                // quantized activations, [B] rows
    void  *actq_h;              // quantized activations for hidden_dim rows
    void  *key_cache, *value_cache;
    size_t act_row_bytes, act_row_bytes_h;
    bool   kv_f16;
    size_t kv_elt;              // 2 (f16) or 4 (f32)
    float *rope_cos, *rope_sin; // [seq_len][rope_dims/2] precomputed
    int    batch;               // allocated batch capacity
} RunState;

// ---------------------------------------------------------------------------
// Tokenizer (GPT-2 byte-level BPE or SentencePiece unigram)
// ---------------------------------------------------------------------------
typedef enum { TOK_BPE = 0, TOK_SPM = 1 } tok_kind_t;

typedef struct { gstr s; int id; int next; } TokEntry;
typedef struct { gstr a, b; int rank; int next; } MergeEntry;

typedef struct {
    tok_kind_t kind;
    int      n_vocab;
    gstr*    vocab;              // zero-copy slices into the mmap
    float*   scores;             // SPM only
    int32_t* types;              // GGUF token types (1 normal .. 4 user defined)
    int*     tok_hash;           // open hashing over vocab strings
    TokEntry* tok_pool;
    int      n_merges;
    MergeEntry* merges;
    int*     merge_hash;
    int      bos_id, eos_id, eot_id, pad_id, unk_id;
    bool     add_bos, add_eos;
    // byte-level codec
    int      byte_to_tok[256];
} Tokenizer;

// ---------------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------------
typedef struct {
    float temperature, top_p, min_p, repeat_penalty, presence_penalty;
    int   top_k, repeat_last_n;
    uint64_t rng;
} Sampler;

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------
typedef struct {
    double t_start, t_prompt_done, t_first_tok, t_end;
    int    n_prompt, n_gen;
    double load_ms, ttft_ms, prefill_tps, gen_tps;
    size_t rss_bytes, peak_rss_bytes;
} PerfStats;

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
typedef struct {
    llm_mmap    map;
    GGUFKV      kv[MAX_KV_PAIRS];
    int         n_kv;
    GGUFTensor  tensors[MAX_TENSORS];
    int         n_tensors;
    int         tensor_hash[TENSOR_HASH];

    Config      config;
    TransformerWeights weights;
    RunState    state;
    Tokenizer   tok;
    Sampler     sampler;
    PerfStats   stats;
    llm_pool    pool;
    int         n_threads;

    uint64_t    model_bytes;
    const char* chat_template;
    uint32_t    chat_template_len;
    int         kv_pos;          // current KV cache fill level
} InferenceEngine;

// ---- profiling (opt-in, zero cost when off) --------------------------------
enum { LLM_PROF_QKV, LLM_PROF_ATTN, LLM_PROF_PROJ, LLM_PROF_FFN, LLM_PROF_FFND,
       LLM_PROF_LMHEAD, LLM_PROF_QUANT, LLM_PROF_NORM, LLM_PROF_OTHER, LLM_PROF_COUNT };
extern bool   llm_profile_enabled;
extern double llm_prof_ms[LLM_PROF_COUNT];
extern size_t llm_prof_bytes[LLM_PROF_COUNT];
extern long   llm_prof_calls[LLM_PROF_COUNT];
const char*   llm_prof_name(int slot);
void          llm_prof_reset(void);

// ---- lifecycle -------------------------------------------------------------
bool  engine_load(InferenceEngine* e, const char* path, int ctx_len, int threads,
                  bool kv_f16, const char* isa_override, bool verbose);
void  engine_free(InferenceEngine* e);

// ---- inference -------------------------------------------------------------
// Runs `n` tokens starting at position `pos`. Logits for the LAST token only
// are written to state.logits (that is all sampling needs).
void  engine_forward_batch(InferenceEngine* e, const int* tokens, int n, int pos);
static inline void engine_forward(InferenceEngine* e, int token, int pos) {
    engine_forward_batch(e, &token, 1, pos);
}

// ---- tokenizer -------------------------------------------------------------
int   tokenizer_encode(const Tokenizer* t, const char* text, int* out, int max_out, bool add_special);
int   tokenizer_decode_piece(const Tokenizer* t, int token, char* buf, int buf_size);
bool  tokenizer_is_eog(const Tokenizer* t, int token);

// ---- small helpers shared with the CLI -------------------------------------
const void* memmem_portable(const void* hay, size_t hn, const void* needle, size_t nn);
bool        tok_has(const Tokenizer* t, const char* z);
const char* human_bytes_public(uint64_t bytes, char* buf, size_t n);

// ---- sampling --------------------------------------------------------------
void  sampler_defaults(Sampler* s);
int   sampler_sample(Sampler* s, float* logits, int n_vocab, const int* history, int n_hist);

#endif // INFER_ENGINE_H
