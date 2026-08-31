#ifndef INFER_ENGINE_H
#define INFER_ENGINE_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include <windows.h>
#include <psapi.h>

#include "gguf_types.h"
#include "simd_ops.h"

#define MAX_GGUF_NAME_LEN 256
#define MAX_TENSORS 4096
#define MAX_KV_PAIRS 1024

// Tensor descriptor
typedef struct {
    char name[MAX_GGUF_NAME_LEN];
    uint32_t n_dims;
    uint64_t ne[4];          // dimensions (ne[0] = cols, ne[1] = rows, ...)
    enum ggml_type type;
    uint64_t offset;         // byte offset in file data section
    void* data;              // direct pointer in mapped memory
} GGUFTensor;

// Model Hyperparameters
typedef struct {
    int dim;                 // hidden_dim / embedding_length
    int hidden_dim;          // intermediate_dim (FFN hidden)
    int n_layers;            // num transformer layers
    int n_heads;             // num query attention heads
    int n_kv_heads;          // num key/value attention heads
    int vocab_size;          // vocabulary size
    int seq_len;             // max sequence length / context window
    int head_dim;            // head dimension = dim / n_heads
    float norm_eps;          // RMSNorm epsilon
    float rope_freq_base;    // RoPE base frequency (e.g. 1000000.0)
    int rope_dimension_count;// RoPE dimension count (usually head_dim)
} Config;

// Per-layer weights
typedef struct {
    GGUFTensor* attn_norm;   // [dim]
    GGUFTensor* wq;          // [dim, n_heads * head_dim]
    GGUFTensor* wk;          // [dim, n_kv_heads * head_dim]
    GGUFTensor* wv;          // [dim, n_kv_heads * head_dim]
    GGUFTensor* wo;          // [n_heads * head_dim, dim]
    GGUFTensor* bq;          // [n_heads * head_dim] (optional bias)
    GGUFTensor* bk;          // [n_kv_heads * head_dim] (optional bias)
    GGUFTensor* bv;          // [n_kv_heads * head_dim] (optional bias)
    GGUFTensor* ffn_norm;   // [dim]
    GGUFTensor* w_gate;      // [dim, hidden_dim]
    GGUFTensor* w_up;        // [dim, hidden_dim]
    GGUFTensor* w_down;      // [hidden_dim, dim]
} LayerWeights;

// Model Weights
typedef struct {
    GGUFTensor* token_embd;  // [dim, vocab_size]
    LayerWeights* layers;    // [n_layers]
    GGUFTensor* output_norm; // [dim]
    GGUFTensor* output;      // [dim, vocab_size] (optional, falls back to token_embd)
} TransformerWeights;

// Execution State & Activation Buffers
typedef struct {
    float* x;                // [dim]
    float* xb;               // [dim]
    float* xb2;              // [dim]
    float* hb;               // [hidden_dim]
    float* hb2;              // [hidden_dim]
    float* q;                // [n_heads * head_dim]
    float* k;                // [n_kv_heads * head_dim]
    float* v;                // [n_kv_heads * head_dim]
    float* att;              // [n_heads * seq_len]
    float* logits;           // [vocab_size]
    // KV Cache
    float* key_cache;        // [n_layers, seq_len, n_kv_heads * head_dim]
    float* value_cache;      // [n_layers, seq_len, n_kv_heads * head_dim]
} RunState;

// Token Hash Node for O(1) BPE lookups
typedef struct TokenNode {
    const char* str;
    int str_len;
    int id;
    struct TokenNode* next;
} TokenNode;

#define TOKEN_HASH_SIZE 262144

// BPE Tokenizer
typedef struct {
    char** vocab;            // token strings
    float* vocab_scores;     // token merge scores
    int vocab_size;
    int max_token_length;
    int bos_token_id;
    int eos_token_id;
    int pad_token_id;
    TokenNode** hash_table;  // [TOKEN_HASH_SIZE]
    TokenNode* node_pool;    // [vocab_size]
} Tokenizer;

// Sampler
typedef struct {
    int vocab_size;
    float temperature;
    float top_p;
    float repeat_penalty;
    int repeat_last_n;
    uint64_t rng_state;
} Sampler;

// Performance Telemetry
typedef struct {
    LARGE_INTEGER freq;
    LARGE_INTEGER t_start;
    LARGE_INTEGER t_first_token;
    LARGE_INTEGER t_end;
    int prompt_tokens;
    int generated_tokens;
    double ttft_ms;
    double prompt_eval_tps;
    double generation_tps;
    size_t peak_ram_bytes;
} PerfStats;

// Inference Context
typedef struct {
    HANDLE hFile;
    HANDLE hMapping;
    void* pMappedData;
    uint64_t fileSize;

    Config config;
    GGUFTensor tensors[MAX_TENSORS];
    int n_tensors;
    TransformerWeights weights;
    RunState state;
    Tokenizer tokenizer;
    Sampler sampler;
    PerfStats stats;
} InferenceEngine;

// API Declarations
bool engine_init(InferenceEngine* eng, const wchar_t* model_path, int max_seq_len);
void engine_free(InferenceEngine* eng);
void engine_forward(InferenceEngine* eng, int token, int pos);
int  engine_sample(InferenceEngine* eng, const int* last_tokens, int n_last);
void tokenizer_init(Tokenizer* tok, int vocab_size);
void tokenizer_free(Tokenizer* tok);
int  tokenizer_encode(const Tokenizer* tok, const char* text, int* tokens, int max_tokens, bool add_bos);
const char* tokenizer_decode(const Tokenizer* tok, int token);
void sampler_init(Sampler* s, int vocab_size, float temp, float top_p, uint64_t seed);
void stats_start(PerfStats* s);
void stats_mark_first_token(PerfStats* s);
void stats_end(PerfStats* s);
void stats_print(const PerfStats* s);

#endif // INFER_ENGINE_H
