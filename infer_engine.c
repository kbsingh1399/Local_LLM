// ============================================================================
//  infer_engine.c - Bare-metal transformer runtime (GGUF, zero-copy, SIMD).
//
//  Contents:
//    1. GGUF reader (bounds-checked, zero-copy)
//    2. Tokenizer: GPT-2 byte-level BPE (rank merges) + SentencePiece fallback
//    3. Sampler: temperature / top-k / top-p / min-p / repetition penalty
//    4. Forward pass: batched prefill GEMM + single-token GEMV decode
// ============================================================================
#include "infer_engine.h"
#include <math.h>
#include <ctype.h>

#define ALIGN64(x) (((x) + 63) & ~((size_t)63))

// ---------------------------------------------------------------------------
// Optional per-phase profiler (zero cost when disabled)
// ---------------------------------------------------------------------------
bool   llm_profile_enabled = false;
double llm_prof_ms[LLM_PROF_COUNT];
size_t llm_prof_bytes[LLM_PROF_COUNT];
long   llm_prof_calls[LLM_PROF_COUNT];
static int g_prof_slot = LLM_PROF_OTHER;

#define PROF_BEGIN(slot) const double _pt0 = llm_profile_enabled ? llm_time_ms() : 0.0; \
                         const int _ps = (slot)
#define PROF_END(bytes)  do { if (llm_profile_enabled) { \
                             llm_prof_ms[_ps] += llm_time_ms() - _pt0; \
                             llm_prof_bytes[_ps] += (bytes); llm_prof_calls[_ps]++; } } while (0)

const char* llm_prof_name(int slot) {
    switch (slot) {
        case LLM_PROF_QKV:    return "attn Q/K/V projections";
        case LLM_PROF_ATTN:   return "attention (scores+values)";
        case LLM_PROF_PROJ:   return "attn output projection";
        case LLM_PROF_FFN:    return "FFN gate/up";
        case LLM_PROF_FFND:   return "FFN down";
        case LLM_PROF_LMHEAD: return "LM head (vocab)";
        case LLM_PROF_QUANT:  return "activation quantization";
        case LLM_PROF_NORM:   return "norms/rope/residual";
        default:              return "other";
    }
}
void llm_prof_reset(void) {
    memset(llm_prof_ms, 0, sizeof(llm_prof_ms));
    memset(llm_prof_bytes, 0, sizeof(llm_prof_bytes));
    memset(llm_prof_calls, 0, sizeof(llm_prof_calls));
}


// ============================================================================
//  1. GGUF reader
// ============================================================================
typedef struct { const uint8_t* p; const uint8_t* end; bool ok; } rdr;

static inline bool rd_need(rdr* r, size_t n) {
    if (!r->ok || (size_t)(r->end - r->p) < n) { r->ok = false; return false; }
    return true;
}
static inline uint8_t  rd_u8 (rdr* r) { if (!rd_need(r,1)) return 0; return *r->p++; }
static inline uint16_t rd_u16(rdr* r) { if (!rd_need(r,2)) return 0; uint16_t v; memcpy(&v,r->p,2); r->p+=2; return v; }
static inline uint32_t rd_u32(rdr* r) { if (!rd_need(r,4)) return 0; uint32_t v; memcpy(&v,r->p,4); r->p+=4; return v; }
static inline uint64_t rd_u64(rdr* r) { if (!rd_need(r,8)) return 0; uint64_t v; memcpy(&v,r->p,8); r->p+=8; return v; }
static inline float    rd_f32(rdr* r) { uint32_t v = rd_u32(r); float f; memcpy(&f,&v,4); return f; }

static inline gstr rd_str(rdr* r) {
    gstr s = {NULL, 0};
    uint64_t n = rd_u64(r);
    if (!r->ok || n > (uint64_t)(r->end - r->p)) { r->ok = false; return s; }
    s.p = (const char*)r->p; s.n = (uint32_t)n;
    r->p += n;
    return s;
}

static size_t gguf_scalar_size(enum gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

static void rd_skip_value(rdr* r, enum gguf_type t, enum gguf_type at, uint64_t alen) {
    if (t == GGUF_TYPE_STRING) { rd_str(r); return; }
    if (t == GGUF_TYPE_ARRAY) {
        if (at == GGUF_TYPE_STRING) { for (uint64_t i = 0; i < alen && r->ok; i++) rd_str(r); return; }
        size_t sz = gguf_scalar_size(at);
        if (sz == 0) { r->ok = false; return; }
        if (rd_need(r, (size_t)(sz * alen))) r->p += sz * alen;
        return;
    }
    size_t sz = gguf_scalar_size(t);
    if (sz == 0) { r->ok = false; return; }
    if (rd_need(r, sz)) r->p += sz;
}

static bool gstr_eq(gstr s, const char* z) {
    size_t n = strlen(z);
    return s.n == n && memcmp(s.p, z, n) == 0;
}

static const GGUFKV* kv_find(const InferenceEngine* e, const char* key) {
    for (int i = 0; i < e->n_kv; i++)
        if (gstr_eq(e->kv[i].key, key)) return &e->kv[i];
    return NULL;
}

// arch-prefixed lookup: "%s.embedding_length" etc.
static const GGUFKV* kv_find_arch(const InferenceEngine* e, const char* suffix) {
    char buf[192];
    snprintf(buf, sizeof(buf), "%s.%s", e->config.arch, suffix);
    return kv_find(e, buf);
}

static bool kv_get_int(const GGUFKV* kv, int64_t* out) {
    if (!kv) return false;
    switch (kv->type) {
        case GGUF_TYPE_UINT8:  *out = *(const uint8_t*)kv->val; return true;
        case GGUF_TYPE_INT8:   *out = *(const int8_t*)kv->val;  return true;
        case GGUF_TYPE_UINT16: { uint16_t v; memcpy(&v,kv->val,2); *out = v; return true; }
        case GGUF_TYPE_INT16:  { int16_t v;  memcpy(&v,kv->val,2); *out = v; return true; }
        case GGUF_TYPE_UINT32: { uint32_t v; memcpy(&v,kv->val,4); *out = v; return true; }
        case GGUF_TYPE_INT32:  { int32_t v;  memcpy(&v,kv->val,4); *out = v; return true; }
        case GGUF_TYPE_UINT64: { uint64_t v; memcpy(&v,kv->val,8); *out = (int64_t)v; return true; }
        case GGUF_TYPE_INT64:  { int64_t v;  memcpy(&v,kv->val,8); *out = v; return true; }
        case GGUF_TYPE_BOOL:   *out = *(const uint8_t*)kv->val ? 1 : 0; return true;
        default: return false;
    }
}

static bool kv_get_f32(const GGUFKV* kv, float* out) {
    if (!kv) return false;
    if (kv->type == GGUF_TYPE_FLOAT32) { memcpy(out, kv->val, 4); return true; }
    if (kv->type == GGUF_TYPE_FLOAT64) { double d; memcpy(&d, kv->val, 8); *out = (float)d; return true; }
    int64_t i;
    if (kv_get_int(kv, &i)) { *out = (float)i; return true; }
    return false;
}

static int kv_int_or(const InferenceEngine* e, const char* key, int def) {
    int64_t v; return kv_get_int(kv_find(e, key), &v) ? (int)v : def;
}
static int kv_int_arch_or(const InferenceEngine* e, const char* suffix, int def) {
    int64_t v; return kv_get_int(kv_find_arch(e, suffix), &v) ? (int)v : def;
}
static float kv_f32_arch_or(const InferenceEngine* e, const char* suffix, float def) {
    float v; return kv_get_f32(kv_find_arch(e, suffix), &v) ? v : def;
}

// ---- tensor lookup ---------------------------------------------------------
static uint32_t hash_bytes(const char* s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

static const GGUFTensor* find_tensor(const InferenceEngine* e, const char* name) {
    uint32_t h = hash_bytes(name, strlen(name)) & (TENSOR_HASH - 1);
    for (int i = e->tensor_hash[h]; i >= 0; i = e->tensors[i].hnext)
        if (strcmp(e->tensors[i].name, name) == 0) return &e->tensors[i];
    return NULL;
}

static const GGUFTensor* find_layer_tensor(const InferenceEngine* e, int layer, const char* suffix) {
    char buf[MAX_NAME_LEN];
    snprintf(buf, sizeof(buf), "blk.%d.%s", layer, suffix);
    return find_tensor(e, buf);
}

// ============================================================================
//  2. Tokenizer
// ============================================================================
static const int  BYTE_ENC_INIT = 0;
static int  g_byte_to_cp[256];
static int  g_cp_to_byte[512];
static bool g_byte_tbl_ready = false;

static void build_byte_tables(void) {
    if (g_byte_tbl_ready) return;
    (void)BYTE_ENC_INIT;
    for (int i = 0; i < 512; i++) g_cp_to_byte[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = direct ? b : (256 + n);
        if (!direct) n++;
        g_byte_to_cp[b] = cp;
        if (cp < 512) g_cp_to_byte[cp] = b;
    }
    g_byte_tbl_ready = true;
}

// UTF-8 encode a codepoint (< 0x800 is all we need for the byte codec)
static int utf8_put(char* out, int cp) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
}

static int utf8_next(const char* s, int len, int* cp) {
    const uint8_t* u = (const uint8_t*)s;
    if (len <= 0) { *cp = -1; return 0; }
    if (u[0] < 0x80) { *cp = u[0]; return 1; }
    if ((u[0] & 0xE0) == 0xC0 && len >= 2) { *cp = ((u[0] & 0x1F) << 6) | (u[1] & 0x3F); return 2; }
    if ((u[0] & 0xF0) == 0xE0 && len >= 3) { *cp = ((u[0] & 0x0F) << 12) | ((u[1] & 0x3F) << 6) | (u[2] & 0x3F); return 3; }
    if ((u[0] & 0xF8) == 0xF0 && len >= 4) {
        *cp = ((u[0] & 0x07) << 18) | ((u[1] & 0x3F) << 12) | ((u[2] & 0x3F) << 6) | (u[3] & 0x3F); return 4;
    }
    *cp = u[0];
    return 1;
}

static void tok_index_vocab(Tokenizer* t) {
    t->tok_hash = (int*)malloc(sizeof(int) * TOKEN_HASH);
    t->tok_pool = (TokEntry*)malloc(sizeof(TokEntry) * t->n_vocab);
    for (int i = 0; i < TOKEN_HASH; i++) t->tok_hash[i] = -1;
    for (int i = 0; i < t->n_vocab; i++) {
        uint32_t h = hash_bytes(t->vocab[i].p, t->vocab[i].n) & (TOKEN_HASH - 1);
        t->tok_pool[i].s = t->vocab[i];
        t->tok_pool[i].id = i;
        t->tok_pool[i].next = t->tok_hash[h];
        t->tok_hash[h] = i;
    }
}

static int tok_lookup(const Tokenizer* t, const char* s, int n) {
    uint32_t h = hash_bytes(s, (size_t)n) & (TOKEN_HASH - 1);
    for (int i = t->tok_hash[h]; i >= 0; i = t->tok_pool[i].next)
        if ((int)t->tok_pool[i].s.n == n && memcmp(t->tok_pool[i].s.p, s, (size_t)n) == 0)
            return t->tok_pool[i].id;
    return -1;
}

static void tok_index_merges(Tokenizer* t) {
    if (t->n_merges <= 0) return;
    t->merge_hash = (int*)malloc(sizeof(int) * MERGE_HASH);
    for (int i = 0; i < MERGE_HASH; i++) t->merge_hash[i] = -1;
    for (int i = 0; i < t->n_merges; i++) {
        uint32_t h = hash_bytes(t->merges[i].a.p, t->merges[i].a.n);
        h = (h * 31u) ^ hash_bytes(t->merges[i].b.p, t->merges[i].b.n);
        h &= (MERGE_HASH - 1);
        t->merges[i].next = t->merge_hash[h];
        t->merge_hash[h] = i;
    }
}

static int merge_rank(const Tokenizer* t, const char* a, int na, const char* b, int nb) {
    if (!t->merge_hash) return -1;
    uint32_t h = hash_bytes(a, (size_t)na);
    h = (h * 31u) ^ hash_bytes(b, (size_t)nb);
    h &= (MERGE_HASH - 1);
    for (int i = t->merge_hash[h]; i >= 0; i = t->merges[i].next) {
        const MergeEntry* m = &t->merges[i];
        if ((int)m->a.n == na && (int)m->b.n == nb &&
            memcmp(m->a.p, a, (size_t)na) == 0 && memcmp(m->b.p, b, (size_t)nb) == 0)
            return m->rank;
    }
    return -1;
}

// ---- GPT-2 style pre-tokenization (approximation of the reference regex) ---
static bool is_letter_cp(int cp) {
    if (cp < 128) return isalpha(cp) != 0;
    return true;    // treat all non-ASCII as letters (CJK, accents, emoji clusters)
}
static bool is_digit_cp(int cp) { return cp >= '0' && cp <= '9'; }
static bool is_space_cp(int cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C; }

// Returns byte length of the next "word" starting at s.
static int next_word(const char* s, int len) {
    int cp, adv = utf8_next(s, len, &cp);
    if (adv == 0) return 0;

    // contractions: 's 't 're 've 'm 'll 'd
    if (cp == '\'' && len >= 2) {
        char c1 = (char)tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (len >= 3) {
            char c2 = (char)tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    int i = 0;
    int lead_space = 0;
    if (cp == ' ') {
        // " x" -> the space joins the following letter/digit/symbol run
        int cp2; int adv2 = utf8_next(s + adv, len - adv, &cp2);
        if (adv2 > 0 && !is_space_cp(cp2)) { lead_space = adv; i = adv; adv = adv2; cp = cp2; }
    }
    (void)lead_space;

    if (is_space_cp(cp)) {                      // run of whitespace
        while (i < len) {
            int c, a = utf8_next(s + i, len - i, &c);
            if (a == 0 || !is_space_cp(c)) break;
            i += a;
        }
        // a trailing single space before a word belongs to that word
        if (i > 1 && i < len) i--;
        return i;
    }
    if (is_letter_cp(cp)) {
        while (i < len) {
            int c, a = utf8_next(s + i, len - i, &c);
            if (a == 0 || !is_letter_cp(c)) break;
            i += a;
        }
        return i;
    }
    if (is_digit_cp(cp)) {
        int ndigits = 0;
        while (i < len && ndigits < 3) {        // Qwen/Llama3 group digits in <=3
            int c, a = utf8_next(s + i, len - i, &c);
            if (a == 0 || !is_digit_cp(c)) break;
            i += a; ndigits++;
        }
        return i;
    }
    // symbol run
    while (i < len) {
        int c, a = utf8_next(s + i, len - i, &c);
        if (a == 0 || is_space_cp(c) || is_letter_cp(c) || is_digit_cp(c)) break;
        i += a;
    }
    return i > 0 ? i : adv;
}

#define MAX_SYMBOLS 1024

// Byte-level BPE for a single pre-token
static int bpe_word(const Tokenizer* t, const char* word, int wlen, int* out, int max_out) {
    char enc[MAX_SYMBOLS * 3];
    int  off[MAX_SYMBOLS + 1];
    int  n = 0, elen = 0;
    for (int i = 0; i < wlen && n < MAX_SYMBOLS; i++) {
        off[n++] = elen;
        elen += utf8_put(enc + elen, g_byte_to_cp[(uint8_t)word[i]]);
    }
    off[n] = elen;
    if (n == 0) return 0;

    // Greedy lowest-rank merges
    for (;;) {
        int best = -1, best_rank = INT32_MAX;
        for (int i = 0; i + 1 < n; i++) {
            int r = merge_rank(t, enc + off[i], off[i+1] - off[i],
                                  enc + off[i+1], off[i+2] - off[i+1]);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
        }
        if (best < 0) break;
        for (int i = best + 1; i < n; i++) off[i] = off[i + 1];
        n--;
    }

    int emitted = 0;
    for (int i = 0; i < n && emitted < max_out; i++) {
        int id = tok_lookup(t, enc + off[i], off[i+1] - off[i]);
        if (id >= 0) { out[emitted++] = id; continue; }
        // byte fallback: emit each byte's own token
        int p = off[i];
        while (p < off[i+1] && emitted < max_out) {
            int cp, a = utf8_next(enc + p, off[i+1] - p, &cp);
            char one[4]; int l = utf8_put(one, cp);
            int bid = tok_lookup(t, one, l);
            if (bid < 0 && cp < 512 && g_cp_to_byte[cp] >= 0) bid = t->byte_to_tok[g_cp_to_byte[cp]];
            if (bid >= 0) out[emitted++] = bid;
            p += a;
        }
    }
    return emitted;
}

// ---- SentencePiece (llama v1/v2 models) ------------------------------------
static int spm_encode(const Tokenizer* t, const char* text, int* out, int max_out) {
    // Replace spaces with U+2581 and prepend one, as SPM does.
    int n = 0;
    char buf[8192];
    int bl = 0;
    bl += utf8_put(buf + bl, 0x2581);
    for (const char* p = text; *p && bl < (int)sizeof(buf) - 4; p++) {
        if (*p == ' ') bl += utf8_put(buf + bl, 0x2581);
        else buf[bl++] = *p;
    }
    // start from single characters
    int  sym_off[MAX_SYMBOLS + 1], ns = 0;
    for (int i = 0; i < bl && ns < MAX_SYMBOLS; ) {
        int cp, a = utf8_next(buf + i, bl - i, &cp);
        sym_off[ns++] = i;
        i += a;
    }
    sym_off[ns] = bl;
    for (;;) {
        float best = -1e30f; int bi = -1, bid = -1;
        for (int i = 0; i + 1 < ns; i++) {
            int id = tok_lookup(t, buf + sym_off[i], sym_off[i+2] - sym_off[i]);
            if (id >= 0 && t->scores && t->scores[id] > best) { best = t->scores[id]; bi = i; bid = id; }
        }
        if (bi < 0) break;
        (void)bid;
        for (int i = bi + 1; i < ns; i++) sym_off[i] = sym_off[i + 1];
        ns--;
    }
    for (int i = 0; i < ns && n < max_out; i++) {
        int id = tok_lookup(t, buf + sym_off[i], sym_off[i+1] - sym_off[i]);
        if (id >= 0) out[n++] = id;
        else for (int b = sym_off[i]; b < sym_off[i+1] && n < max_out; b++) {
            char hex[8]; snprintf(hex, sizeof(hex), "<0x%02X>", (uint8_t)buf[b]);
            int hid = tok_lookup(t, hex, (int)strlen(hex));
            if (hid >= 0) out[n++] = hid;
        }
    }
    return n;
}

int tokenizer_encode(const Tokenizer* t, const char* text, int* out, int max_out, bool add_special) {
    build_byte_tables();
    int n = 0;
    if (add_special && t->add_bos && t->bos_id >= 0 && n < max_out) out[n++] = t->bos_id;
    if (!text || !*text) return n;

    if (t->kind == TOK_SPM) {
        n += spm_encode(t, text, out + n, max_out - n);
        return n;
    }

    const int len = (int)strlen(text);
    int i = 0;
    while (i < len && n < max_out) {
        // 1. special / control tokens are matched verbatim, longest first
        if (text[i] == '<' || text[i] == '[') {
            int best_id = -1, best_len = 0;
            for (int L = 2; L <= 48 && i + L <= len; L++) {
                int id = tok_lookup(t, text + i, L);
                if (id >= 0 && t->types && (t->types[id] == 3 || t->types[id] == 4) && L > best_len) {
                    best_id = id; best_len = L;
                }
            }
            if (best_id >= 0) { out[n++] = best_id; i += best_len; continue; }
        }
        int wl = next_word(text + i, len - i);
        if (wl <= 0) wl = 1;
        n += bpe_word(t, text + i, wl, out + n, max_out - n);
        i += wl;
    }
    return n;
}

int tokenizer_decode_piece(const Tokenizer* t, int token, char* buf, int buf_size) {
    build_byte_tables();
    if (token < 0 || token >= t->n_vocab) { buf[0] = 0; return 0; }
    gstr s = t->vocab[token];
    int out = 0;

    if (t->kind == TOK_SPM) {
        // <0xXX> byte tokens and U+2581 spaces
        if (s.n == 6 && s.p[0] == '<' && s.p[1] == '0' && s.p[2] == 'x') {
            char hex[3] = { s.p[3], s.p[4], 0 };
            if (out < buf_size - 1) buf[out++] = (char)strtol(hex, NULL, 16);
            buf[out] = 0;
            return out;
        }
        for (uint32_t i = 0; i < s.n && out < buf_size - 4; ) {
            int cp, a = utf8_next(s.p + i, (int)(s.n - i), &cp);
            if (cp == 0x2581) buf[out++] = ' ';
            else { memcpy(buf + out, s.p + i, (size_t)a); out += a; }
            i += a;
        }
        buf[out] = 0;
        return out;
    }

    // Control tokens are printed verbatim only when they are user-defined text
    for (uint32_t i = 0; i < s.n && out < buf_size - 4; ) {
        int cp, a = utf8_next(s.p + i, (int)(s.n - i), &cp);
        if (a == 0) break;
        int b = (cp >= 0 && cp < 512) ? g_cp_to_byte[cp] : -1;
        if (b >= 0) buf[out++] = (char)b;
        else { memcpy(buf + out, s.p + i, (size_t)a); out += a; }
        i += a;
    }
    buf[out] = 0;
    return out;
}

bool tokenizer_is_eog(const Tokenizer* t, int token) {
    if (token < 0) return true;
    if (token == t->eos_id || token == t->eot_id) return true;
    if (t->types && token < t->n_vocab && t->types[token] == 3) {
        // treat <|endoftext|>, <|im_end|>, <|eot_id|> style controls as stops
        gstr s = t->vocab[token];
        if ((s.n >= 9 && memcmp(s.p, "<|end", 5) == 0) ||
            (s.n >= 9 && memcmp(s.p, "<|eot", 5) == 0) ||
            (s.n >= 9 && memcmp(s.p, "<|im_end", 8) == 0)) return true;
    }
    return false;
}

// ---- helpers exported to the CLI -------------------------------------------
const void* memmem_portable(const void* hay, size_t hn, const void* needle, size_t nn) {
    if (nn == 0 || hn < nn) return NULL;
    const uint8_t* h = (const uint8_t*)hay;
    for (size_t i = 0; i + nn <= hn; i++)
        if (memcmp(h + i, needle, nn) == 0) return h + i;
    return NULL;
}

bool tok_has(const Tokenizer* t, const char* z) {
    return t->tok_hash && tok_lookup(t, z, (int)strlen(z)) >= 0;
}

// ============================================================================
//  3. Sampler
// ============================================================================
void sampler_defaults(Sampler* s) {
    s->temperature = 0.7f;
    s->top_p = 0.9f;
    s->top_k = 40;
    s->min_p = 0.05f;
    s->repeat_penalty = 1.1f;
    s->presence_penalty = 0.0f;
    s->repeat_last_n = 64;
    s->rng = 0x853c49e6748fea9bULL;
}

static inline uint32_t rng_next(uint64_t* st) {
    *st ^= *st >> 12; *st ^= *st << 25; *st ^= *st >> 27;
    return (uint32_t)((*st * 0x2545F4914F6CDD1DULL) >> 32);
}
static inline float rng_f32(uint64_t* st) { return (float)(rng_next(st) >> 8) / 16777216.0f; }

typedef struct { float p; int i; } PIdx;

static int cmp_pidx(const void* a, const void* b) {
    float x = ((const PIdx*)a)->p, y = ((const PIdx*)b)->p;
    return (x < y) - (x > y);   // descending
}

int sampler_sample(Sampler* s, float* logits, int n_vocab, const int* hist, int n_hist) {
    // --- repetition / presence penalty over the last N tokens ---
    if ((s->repeat_penalty != 1.0f || s->presence_penalty != 0.0f) && hist && n_hist > 0) {
        int start = n_hist > s->repeat_last_n ? n_hist - s->repeat_last_n : 0;
        for (int i = start; i < n_hist; i++) {
            int tk = hist[i];
            if (tk < 0 || tk >= n_vocab) continue;
            logits[tk] = logits[tk] > 0 ? logits[tk] / s->repeat_penalty
                                        : logits[tk] * s->repeat_penalty;
            logits[tk] -= s->presence_penalty;
        }
    }

    // --- greedy ---
    if (s->temperature <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n_vocab; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }

    // --- top-k pre-filter (partial selection, O(n) for k << n) ---
    int k = (s->top_k > 0 && s->top_k < n_vocab) ? s->top_k : n_vocab;
    static PIdx* cand = NULL;
    static int cand_cap = 0;
    if (cand_cap < n_vocab) {
        cand = (PIdx*)realloc(cand, sizeof(PIdx) * (size_t)n_vocab);
        cand_cap = n_vocab;
    }
    for (int i = 0; i < n_vocab; i++) { cand[i].p = logits[i]; cand[i].i = i; }

    if (k < n_vocab) {
        // quickselect the top-k by logit
        int lo = 0, hi = n_vocab - 1;
        while (lo < hi) {
            float pivot = cand[(lo + hi) / 2].p;
            int i = lo, j = hi;
            while (i <= j) {
                while (cand[i].p > pivot) i++;
                while (cand[j].p < pivot) j--;
                if (i <= j) { PIdx t = cand[i]; cand[i] = cand[j]; cand[j] = t; i++; j--; }
            }
            if (k - 1 <= j) hi = j; else if (k - 1 >= i) lo = i; else break;
        }
    }
    qsort(cand, (size_t)k, sizeof(PIdx), cmp_pidx);

    // --- softmax over the survivors with temperature ---
    const float inv_t = 1.0f / s->temperature;
    float maxl = cand[0].p;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) { cand[i].p = expf((cand[i].p - maxl) * inv_t); sum += cand[i].p; }
    for (int i = 0; i < k; i++) cand[i].p /= sum;

    // --- min-p: drop everything below min_p * p_max ---
    int n = k;
    if (s->min_p > 0.0f) {
        float thresh = s->min_p * cand[0].p;
        int m = 0;
        while (m < n && cand[m].p >= thresh) m++;
        if (m > 0) n = m;
    }

    // --- top-p (nucleus) ---
    if (s->top_p < 1.0f) {
        float cum = 0.0f;
        int m = 0;
        for (; m < n; m++) { cum += cand[m].p; if (cum >= s->top_p) { m++; break; } }
        n = m > 0 ? m : 1;
    }

    float total = 0.0f;
    for (int i = 0; i < n; i++) total += cand[i].p;
    float r = rng_f32(&s->rng) * total, c = 0.0f;
    for (int i = 0; i < n; i++) { c += cand[i].p; if (r <= c) return cand[i].i; }
    return cand[n - 1].i;
}

// ============================================================================
//  4. Matmul: threaded, activation-quantized, batched over tokens
// ============================================================================
typedef struct {
    float*            out;       // [B][rows]
    const uint8_t*    wdata;
    size_t            row_bytes;
    const uint8_t*    act;       // [B] quantized activation rows
    size_t            act_bytes;
    int               rows, cols, B;
    llm_vec_dot_fn    dot;
} MMJob;

static void mm_task(void* ctx, int begin, int end, int tid) {
    (void)tid;
    const MMJob* j = (const MMJob*)ctx;
    const int B = j->B;
    for (int r = begin; r < end; r++) {
        const void* w = j->wdata + (size_t)r * j->row_bytes;
        // Inner loop over the batch reuses the weight row straight from L1/L2:
        // this turns prefill from bandwidth-bound GEMV into compute-bound GEMM.
        for (int b = 0; b < B; b++)
            j->out[(size_t)b * j->rows + r] = j->dot(j->cols, w, j->act + (size_t)b * j->act_bytes);
    }
}

// out[b*rows + r] = W[r] . in[b]
static void matmul(InferenceEngine* e, float* out, const GGUFTensor* W,
                   const float* in, int rows, int cols, int B) {
    if (!W || !W->data) { memset(out, 0, sizeof(float) * (size_t)rows * (size_t)B); return; }

    const enum ggml_type t = W->type;
    const int fmt = llm_activation_format(t);
    uint8_t* act = (uint8_t*)e->state.actq;
    size_t act_bytes;

    const double _qt0 = llm_profile_enabled ? llm_time_ms() : 0.0;
    if (fmt == 1) {
        act_bytes = ALIGN64((size_t)(cols / QK8_1) * sizeof(block_q8_1));
        for (int b = 0; b < B; b++)
            LLMK->quantize_row_q8_1(in + (size_t)b * cols, act + (size_t)b * act_bytes, cols);
    } else if (fmt == 2) {
        act_bytes = ALIGN64((size_t)(cols / QK_K) * sizeof(block_q8_K));
        for (int b = 0; b < B; b++)
            LLMK->quantize_row_q8_K(in + (size_t)b * cols, act + (size_t)b * act_bytes, cols);
    } else {
        act = (uint8_t*)in;
        act_bytes = (size_t)cols * sizeof(float);
    }
    if (llm_profile_enabled) {
        llm_prof_ms[LLM_PROF_QUANT] += llm_time_ms() - _qt0;
        llm_prof_calls[LLM_PROF_QUANT]++;
    }

    const double _mt0 = llm_profile_enabled ? llm_time_ms() : 0.0;
    MMJob job = {
        .out = out, .wdata = (const uint8_t*)W->data,
        .row_bytes = ggml_row_size(t, cols),
        .act = act, .act_bytes = act_bytes,
        .rows = rows, .cols = cols, .B = B,
        .dot = LLMK->vec_dot[t],
    };
    llm_pool_for(&e->pool, mm_task, &job, rows);
    if (llm_profile_enabled) {
        llm_prof_ms[g_prof_slot] += llm_time_ms() - _mt0;
        llm_prof_bytes[g_prof_slot] += job.row_bytes * (size_t)rows;
        llm_prof_calls[g_prof_slot]++;
    }
}

#define PROF_SLOT(s) do { if (llm_profile_enabled) g_prof_slot = (s); } while (0)

// ============================================================================
//  RoPE
// ============================================================================
static void build_rope_tables(InferenceEngine* e) {
    const Config* c = &e->config;
    const int rd = c->rope_dims, half = rd / 2;
    e->state.rope_cos = (float*)llm_aligned_alloc((size_t)c->seq_len * half * sizeof(float), 64);
    e->state.rope_sin = (float*)llm_aligned_alloc((size_t)c->seq_len * half * sizeof(float), 64);
    for (int pos = 0; pos < c->seq_len; pos++) {
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(c->rope_freq_base, (float)(2 * i) / (float)rd);
            float theta = (float)pos * freq * c->rope_freq_scale;
            e->state.rope_cos[(size_t)pos * half + i] = cosf(theta);
            e->state.rope_sin[(size_t)pos * half + i] = sinf(theta);
        }
    }
}

static void apply_rope(const InferenceEngine* e, float* vec, int n_heads, int pos) {
    const Config* c = &e->config;
    const int hd = c->head_dim, rd = c->rope_dims, half = rd / 2;
    const float* cosv = e->state.rope_cos + (size_t)pos * half;
    const float* sinv = e->state.rope_sin + (size_t)pos * half;
    for (int h = 0; h < n_heads; h++) {
        float* v = vec + (size_t)h * hd;
        if (c->rope_type == ROPE_NEOX) {
            for (int i = 0; i < half; i++) {
                const float x0 = v[i], x1 = v[i + half];
                v[i]        = x0 * cosv[i] - x1 * sinv[i];
                v[i + half] = x0 * sinv[i] + x1 * cosv[i];
            }
        } else {
            for (int i = 0; i < half; i++) {
                const float x0 = v[2*i], x1 = v[2*i + 1];
                v[2*i]     = x0 * cosv[i] - x1 * sinv[i];
                v[2*i + 1] = x0 * sinv[i] + x1 * cosv[i];
            }
        }
    }
}

// ============================================================================
//  Attention (parallel over heads)
// ============================================================================
typedef struct {
    InferenceEngine* e;
    int   layer, pos, b;
    float* xb;      // output [n_heads*head_dim]
    float* q;
} AttnJob;

static void attn_task(void* ctx, int begin, int end, int tid) {
    (void)tid;
    AttnJob* j = (AttnJob*)ctx;
    InferenceEngine* e = j->e;
    const Config* c = &e->config;
    const int hd = c->head_dim;
    const int kv_dim = c->n_kv_heads * hd;
    const int kv_mul = c->n_heads / c->n_kv_heads;
    const int T = j->pos + 1;                 // number of cached positions
    const float scale = 1.0f / sqrtf((float)hd);
    const size_t elt = e->state.kv_elt;
    const size_t layer_off = (size_t)j->layer * (size_t)c->seq_len * (size_t)kv_dim;

    for (int h = begin; h < end; h++) {
        const float* qh = j->q + (size_t)h * hd;
        float* att = e->state.att + (size_t)h * c->seq_len;
        const int kvh = h / kv_mul;

        const uint8_t* kbase = (const uint8_t*)e->state.key_cache +
                               (layer_off + (size_t)kvh * hd) * elt;
        const size_t stride = (size_t)kv_dim * elt;

        if (e->state.kv_f16) {
            llm_vec_dot_fn f16dot = LLMK->vec_dot[GGML_TYPE_F16];
            for (int t = 0; t < T; t++)
                att[t] = f16dot(hd, kbase + (size_t)t * stride, qh) * scale;
        } else {
            for (int t = 0; t < T; t++)
                att[t] = LLMK->vec_dot_f32(hd, (const float*)(kbase + (size_t)t * stride), qh) * scale;
        }

        LLMK->softmax(att, T);

        float* dst = j->xb + (size_t)h * hd;
        memset(dst, 0, sizeof(float) * (size_t)hd);
        const uint8_t* vbase = (const uint8_t*)e->state.value_cache +
                               (layer_off + (size_t)kvh * hd) * elt;
        if (e->state.kv_f16) {
            for (int t = 0; t < T; t++) {
                const float a = att[t];
                if (a > 1e-8f) LLMK->vec_scale_add_f16(dst, vbase + (size_t)t * stride, a, hd);
            }
        } else {
            for (int t = 0; t < T; t++) {
                const float a = att[t];
                if (a > 1e-8f) LLMK->vec_scale_add(dst, (const float*)(vbase + (size_t)t * stride), a, hd);
            }
        }
    }
}

// ============================================================================
//  Forward pass
// ============================================================================
static void add_bias(float* x, const GGUFTensor* b, int n, int B, int rows) {
    if (!b || !b->data) return;
    static float tmp[65536];
    const float* bias;
    if (b->type == GGML_TYPE_F32) bias = (const float*)b->data;
    else { LLMK->dequantize_row(b->type, b->data, tmp, n); bias = tmp; }
    for (int k = 0; k < B; k++) {
        float* p = x + (size_t)k * rows;
        for (int i = 0; i < n; i++) p[i] += bias[i];
    }
}

void engine_forward_batch(InferenceEngine* e, const int* tokens, int n_tok, int pos0) {
    const Config* c = &e->config;
    RunState* s = &e->state;
    const int dim = c->dim, hdim = c->hidden_dim, hd = c->head_dim;
    const int q_dim = c->n_heads * hd, kv_dim = c->n_kv_heads * hd;
    const size_t elt = s->kv_elt;

    // ---- embeddings ----
    const GGUFTensor* emb = e->weights.token_embd;
    const size_t emb_row = ggml_row_size(emb->type, dim);
    for (int b = 0; b < n_tok; b++) {
        const void* row = (const uint8_t*)emb->data + (size_t)tokens[b] * emb_row;
        LLMK->dequantize_row(emb->type, row, s->x + (size_t)b * dim, dim);
    }

    for (int l = 0; l < c->n_layers; l++) {
        const LayerWeights* w = &e->weights.layers[l];

        // ---- attention norm ----
        const float* an = w->attn_norm ? (const float*)w->attn_norm->data : NULL;
        for (int b = 0; b < n_tok; b++)
            LLMK->rmsnorm(s->xb + (size_t)b * dim, s->x + (size_t)b * dim, an, dim, c->norm_eps);

        // ---- QKV projections (batched) ----
        PROF_SLOT(LLM_PROF_QKV);
        matmul(e, s->q, w->wq, s->xb, q_dim,  dim, n_tok);
        matmul(e, s->k, w->wk, s->xb, kv_dim, dim, n_tok);
        matmul(e, s->v, w->wv, s->xb, kv_dim, dim, n_tok);
        add_bias(s->q, w->bq, q_dim,  n_tok, q_dim);
        add_bias(s->k, w->bk, kv_dim, n_tok, kv_dim);
        add_bias(s->v, w->bv, kv_dim, n_tok, kv_dim);

        const size_t layer_off = (size_t)l * (size_t)c->seq_len * (size_t)kv_dim;

        // ---- RoPE + KV cache store ----
        for (int b = 0; b < n_tok; b++) {
            const int pos = pos0 + b;
            apply_rope(e, s->q + (size_t)b * q_dim,  c->n_heads,    pos);
            apply_rope(e, s->k + (size_t)b * kv_dim, c->n_kv_heads, pos);
            uint8_t* kdst = (uint8_t*)s->key_cache   + (layer_off + (size_t)pos * kv_dim) * elt;
            uint8_t* vdst = (uint8_t*)s->value_cache + (layer_off + (size_t)pos * kv_dim) * elt;
            if (s->kv_f16) {
                LLMK->cvt_f32_to_f16(kdst, s->k + (size_t)b * kv_dim, kv_dim);
                LLMK->cvt_f32_to_f16(vdst, s->v + (size_t)b * kv_dim, kv_dim);
            } else {
                memcpy(kdst, s->k + (size_t)b * kv_dim, (size_t)kv_dim * 4);
                memcpy(vdst, s->v + (size_t)b * kv_dim, (size_t)kv_dim * 4);
            }
        }

        // ---- causal self-attention, one token at a time, heads in parallel ----
        {
            const double _at0 = llm_profile_enabled ? llm_time_ms() : 0.0;
            for (int b = 0; b < n_tok; b++) {
                AttnJob aj = { e, l, pos0 + b, b, s->xb + (size_t)b * dim, s->q + (size_t)b * q_dim };
                llm_pool_for(&e->pool, attn_task, &aj, c->n_heads);
            }
            if (llm_profile_enabled) {
                llm_prof_ms[LLM_PROF_ATTN] += llm_time_ms() - _at0;
                llm_prof_bytes[LLM_PROF_ATTN] += (size_t)n_tok * (size_t)(pos0 + 1) *
                                                 (size_t)kv_dim * 2 * s->kv_elt;
                llm_prof_calls[LLM_PROF_ATTN]++;
            }
        }

        // ---- output projection + residual ----
        PROF_SLOT(LLM_PROF_PROJ);
        matmul(e, s->xb2, w->wo, s->xb, dim, q_dim, n_tok);
        for (int b = 0; b < n_tok; b++) {
            float* x = s->x + (size_t)b * dim;
            const float* y = s->xb2 + (size_t)b * dim;
            for (int i = 0; i < dim; i++) x[i] += y[i];
        }

        // ---- FFN ----
        const float* fn = w->ffn_norm ? (const float*)w->ffn_norm->data : NULL;
        for (int b = 0; b < n_tok; b++)
            LLMK->rmsnorm(s->xb + (size_t)b * dim, s->x + (size_t)b * dim, fn, dim, c->norm_eps);

        PROF_SLOT(LLM_PROF_FFN);
        matmul(e, s->hb,  w->w_gate, s->xb, hdim, dim, n_tok);
        matmul(e, s->hb2, w->w_up,   s->xb, hdim, dim, n_tok);
        for (int b = 0; b < n_tok; b++)
            LLMK->swiglu(s->hb + (size_t)b * hdim, s->hb + (size_t)b * hdim,
                         s->hb2 + (size_t)b * hdim, hdim);

        PROF_SLOT(LLM_PROF_FFND);
        matmul(e, s->xb2, w->w_down, s->hb, dim, hdim, n_tok);
        for (int b = 0; b < n_tok; b++) {
            float* x = s->x + (size_t)b * dim;
            const float* y = s->xb2 + (size_t)b * dim;
            for (int i = 0; i < dim; i++) x[i] += y[i];
        }
    }

    // ---- final norm + LM head (last token only: that is all sampling needs) ----
    const float* on = e->weights.output_norm ? (const float*)e->weights.output_norm->data : NULL;
    const float* xlast = s->x + (size_t)(n_tok - 1) * dim;
    LLMK->rmsnorm(s->xb, xlast, on, dim, c->norm_eps);
    PROF_SLOT(LLM_PROF_LMHEAD);
    matmul(e, s->logits, e->weights.output, s->xb, c->vocab_size, dim, 1);
    if (c->logit_scale != 1.0f)
        for (int i = 0; i < c->vocab_size; i++) s->logits[i] *= c->logit_scale;
}

// ============================================================================
//  Model loading
// ============================================================================
const char* human_bytes_public(uint64_t b, char* buf, size_t n) {
    const char* u[] = { "B", "KB", "MB", "GB", "TB" };
    double v = (double)b;
    int i = 0;
    while (v >= 1024.0 && i < 4) { v /= 1024.0; i++; }
    snprintf(buf, n, "%.2f %s", v, u[i]);
    return buf;
}

static void load_tokenizer(InferenceEngine* e) {
    Tokenizer* t = &e->tok;
    memset(t, 0, sizeof(*t));
    t->bos_id = t->eos_id = t->eot_id = t->pad_id = t->unk_id = -1;
    build_byte_tables();

    const GGUFKV* model = kv_find(e, "tokenizer.ggml.model");
    t->kind = TOK_BPE;
    if (model && model->type == GGUF_TYPE_STRING) {
        gstr s = { (const char*)model->val + 8, 0 };
        uint64_t len; memcpy(&len, model->val, 8);
        s.n = (uint32_t)len;
        if (gstr_eq(s, "llama") || gstr_eq(s, "spm")) t->kind = TOK_SPM;
    }

    const GGUFKV* toks = kv_find(e, "tokenizer.ggml.tokens");
    if (!toks || toks->type != GGUF_TYPE_ARRAY) return;
    t->n_vocab = (int)toks->arr_len;
    t->vocab = (gstr*)malloc(sizeof(gstr) * (size_t)t->n_vocab);
    {
        rdr r = { toks->val, (const uint8_t*)e->map.data + e->map.size, true };
        for (int i = 0; i < t->n_vocab && r.ok; i++) t->vocab[i] = rd_str(&r);
    }
    tok_index_vocab(t);

    const GGUFKV* sc = kv_find(e, "tokenizer.ggml.scores");
    if (sc && sc->type == GGUF_TYPE_ARRAY && (int)sc->arr_len >= t->n_vocab) {
        t->scores = (float*)malloc(sizeof(float) * (size_t)t->n_vocab);
        memcpy(t->scores, sc->val, sizeof(float) * (size_t)t->n_vocab);
    }
    const GGUFKV* ty = kv_find(e, "tokenizer.ggml.token_type");
    if (ty && ty->type == GGUF_TYPE_ARRAY && (int)ty->arr_len >= t->n_vocab) {
        t->types = (int32_t*)malloc(sizeof(int32_t) * (size_t)t->n_vocab);
        memcpy(t->types, ty->val, sizeof(int32_t) * (size_t)t->n_vocab);
    }
    const GGUFKV* mg = kv_find(e, "tokenizer.ggml.merges");
    if (mg && mg->type == GGUF_TYPE_ARRAY && mg->arr_len > 0) {
        t->n_merges = (int)mg->arr_len;
        t->merges = (MergeEntry*)malloc(sizeof(MergeEntry) * (size_t)t->n_merges);
        rdr r = { mg->val, (const uint8_t*)e->map.data + e->map.size, true };
        int kept = 0;
        for (int i = 0; i < t->n_merges && r.ok; i++) {
            gstr m = rd_str(&r);
            const char* sp = (const char*)memchr(m.p, ' ', m.n);
            if (!sp) continue;
            t->merges[kept].a.p = m.p;
            t->merges[kept].a.n = (uint32_t)(sp - m.p);
            t->merges[kept].b.p = sp + 1;
            t->merges[kept].b.n = (uint32_t)(m.n - (uint32_t)(sp - m.p) - 1);
            t->merges[kept].rank = i;
            kept++;
        }
        t->n_merges = kept;
        tok_index_merges(t);
    }

    t->bos_id = kv_int_or(e, "tokenizer.ggml.bos_token_id", -1);
    t->eos_id = kv_int_or(e, "tokenizer.ggml.eos_token_id", -1);
    t->eot_id = kv_int_or(e, "tokenizer.ggml.eot_token_id", -1);
    t->pad_id = kv_int_or(e, "tokenizer.ggml.padding_token_id", -1);
    t->unk_id = kv_int_or(e, "tokenizer.ggml.unknown_token_id", -1);
    t->add_bos = kv_int_or(e, "tokenizer.ggml.add_bos_token", t->kind == TOK_SPM ? 1 : 0) != 0;
    t->add_eos = kv_int_or(e, "tokenizer.ggml.add_eos_token", 0) != 0;

    // per-byte fallback tokens
    for (int b = 0; b < 256; b++) {
        char one[4];
        int l = utf8_put(one, g_byte_to_cp[b]);
        int id = tok_lookup(t, one, l);
        if (id < 0) {
            char hex[8];
            snprintf(hex, sizeof(hex), "<0x%02X>", b);
            id = tok_lookup(t, hex, (int)strlen(hex));
        }
        t->byte_to_tok[b] = id;
    }
}

bool engine_load(InferenceEngine* e, const char* path, int ctx_len, int threads,
                 bool kv_f16, const char* isa_override, bool verbose) {
    memset(e, 0, sizeof(*e));
    const double t0 = llm_time_ms();

    llm_kernels_init(isa_override);

    if (!llm_mmap_open(&e->map, path)) {
        fprintf(stderr, "[!] cannot open model file: %s\n", path);
        return false;
    }
    e->model_bytes = e->map.size;

    rdr r = { (const uint8_t*)e->map.data, (const uint8_t*)e->map.data + e->map.size, true };
    if (rd_u32(&r) != GGUF_MAGIC) {
        fprintf(stderr, "[!] not a GGUF file (bad magic): %s\n", path);
        llm_mmap_close(&e->map);
        return false;
    }
    const uint32_t version = rd_u32(&r);
    if (version < 2 || version > 3) fprintf(stderr, "[!] warning: unusual GGUF version %u\n", version);
    const uint64_t n_tensors = rd_u64(&r);
    const uint64_t n_kv      = rd_u64(&r);
    if (!r.ok || n_tensors > MAX_TENSORS || n_kv > MAX_KV_PAIRS) {
        fprintf(stderr, "[!] GGUF header out of range (%llu tensors, %llu kv)\n",
                (unsigned long long)n_tensors, (unsigned long long)n_kv);
        llm_mmap_close(&e->map);
        return false;
    }

    // ---- metadata ----
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv && r.ok; i++) {
        GGUFKV* kv = &e->kv[e->n_kv];
        kv->key = rd_str(&r);
        kv->type = (enum gguf_type)rd_u32(&r);
        kv->arr_type = GGUF_TYPE_COUNT;
        kv->arr_len = 0;
        if (kv->type == GGUF_TYPE_ARRAY) {
            kv->arr_type = (enum gguf_type)rd_u32(&r);
            kv->arr_len  = rd_u64(&r);
        }
        kv->val = r.p;
        rd_skip_value(&r, kv->type, kv->arr_type, kv->arr_len);
        if (!r.ok) break;
        e->n_kv++;
    }
    if (!r.ok) {
        fprintf(stderr, "[!] corrupt GGUF metadata\n");
        llm_mmap_close(&e->map);
        return false;
    }

    // ---- tensor descriptors ----
    for (int i = 0; i < TENSOR_HASH; i++) e->tensor_hash[i] = -1;
    for (uint64_t i = 0; i < n_tensors && r.ok; i++) {
        GGUFTensor* t = &e->tensors[e->n_tensors];
        gstr nm = rd_str(&r);
        uint32_t cp = nm.n < MAX_NAME_LEN - 1 ? nm.n : MAX_NAME_LEN - 1;
        memcpy(t->name, nm.p, cp);
        t->name[cp] = 0;
        t->n_dims = rd_u32(&r);
        if (t->n_dims > 4) { r.ok = false; break; }
        for (uint32_t d = 0; d < 4; d++) t->ne[d] = (d < t->n_dims) ? rd_u64(&r) : 1;
        t->type = (enum ggml_type)rd_u32(&r);
        t->offset = rd_u64(&r);
        if (!r.ok) break;
        uint32_t h = hash_bytes(t->name, strlen(t->name)) & (TENSOR_HASH - 1);
        t->hnext = e->tensor_hash[h];
        e->tensor_hash[h] = e->n_tensors;
        e->n_tensors++;
    }

    const GGUFKV* al = kv_find(e, "general.alignment");
    { int64_t v; if (kv_get_int(al, &v) && v > 0) alignment = (uint64_t)v; }

    const uint64_t hdr_end = (uint64_t)(r.p - (const uint8_t*)e->map.data);
    const uint64_t data_base = (hdr_end + alignment - 1) & ~(alignment - 1);
    for (int i = 0; i < e->n_tensors; i++) {
        GGUFTensor* t = &e->tensors[i];
        uint64_t nelem = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
        t->nbytes = ggml_row_size(t->type, (int64_t)nelem);
        uint64_t off = data_base + t->offset;
        if (off + t->nbytes > e->map.size) {
            fprintf(stderr, "[!] tensor '%s' extends past end of file\n", t->name);
            llm_mmap_close(&e->map);
            return false;
        }
        t->data = (const uint8_t*)e->map.data + off;
        if (!ggml_type_supported(t->type)) {
            fprintf(stderr, "[!] tensor '%s' uses unsupported type id %d\n", t->name, (int)t->type);
            llm_mmap_close(&e->map);
            return false;
        }
    }

    // ---- config ----
    Config* c = &e->config;
    const GGUFKV* arch = kv_find(e, "general.architecture");
    strcpy(c->arch, "llama");
    if (arch && arch->type == GGUF_TYPE_STRING) {
        uint64_t len; memcpy(&len, arch->val, 8);
        uint32_t cp2 = len < sizeof(c->arch) - 1 ? (uint32_t)len : (uint32_t)sizeof(c->arch) - 1;
        memcpy(c->arch, (const char*)arch->val + 8, cp2);
        c->arch[cp2] = 0;
    }
    const GGUFKV* nm = kv_find(e, "general.name");
    strcpy(c->name, "unknown");
    if (nm && nm->type == GGUF_TYPE_STRING) {
        uint64_t len; memcpy(&len, nm->val, 8);
        uint32_t cp2 = len < sizeof(c->name) - 1 ? (uint32_t)len : (uint32_t)sizeof(c->name) - 1;
        memcpy(c->name, (const char*)nm->val + 8, cp2);
        c->name[cp2] = 0;
    }

    c->dim         = kv_int_arch_or(e, "embedding_length", 0);
    c->hidden_dim  = kv_int_arch_or(e, "feed_forward_length", 0);
    c->n_layers    = kv_int_arch_or(e, "block_count", 0);
    c->n_heads     = kv_int_arch_or(e, "attention.head_count", 0);
    c->n_kv_heads  = kv_int_arch_or(e, "attention.head_count_kv", c->n_heads);
    c->train_ctx   = kv_int_arch_or(e, "context_length", 2048);
    c->norm_eps    = kv_f32_arch_or(e, "attention.layer_norm_rms_epsilon", 1e-5f);
    c->rope_freq_base = kv_f32_arch_or(e, "rope.freq_base", 10000.0f);
    c->rope_dims   = kv_int_arch_or(e, "rope.dimension_count", 0);
    c->logit_scale = 1.0f;
    c->rope_freq_scale = 1.0f;
    { float sc2; if (kv_get_f32(kv_find_arch(e, "rope.scaling.factor"), &sc2) && sc2 > 0) c->rope_freq_scale = 1.0f / sc2; }

    const GGUFTensor* temb = find_tensor(e, "token_embd.weight");
    if (!temb) { fprintf(stderr, "[!] token_embd.weight missing\n"); llm_mmap_close(&e->map); return false; }
    if (c->dim == 0) c->dim = (int)temb->ne[0];
    c->vocab_size = (int)temb->ne[1];

    int hd = kv_int_arch_or(e, "attention.key_length", 0);
    c->head_dim = hd > 0 ? hd : (c->n_heads ? c->dim / c->n_heads : 0);
    if (c->rope_dims == 0) c->rope_dims = c->head_dim;
    if (c->hidden_dim == 0) {
        const GGUFTensor* g = find_layer_tensor(e, 0, "ffn_gate.weight");
        if (g) c->hidden_dim = (int)g->ne[1];
    }

    // RoPE style: NeoX (split halves) for qwen2/phi/stablelm/gptneox, normal
    // (interleaved pairs) for llama/mistral - matches llama.cpp's rope_type.
    c->rope_type = ROPE_NORM;
    if (strstr(c->arch, "qwen") || strstr(c->arch, "phi") || strstr(c->arch, "neox") ||
        strstr(c->arch, "stablelm") || strstr(c->arch, "gemma") || strstr(c->arch, "olmo"))
        c->rope_type = ROPE_NEOX;

    int default_ctx = (c->train_ctx > 0 && c->train_ctx < 4096) ? c->train_ctx : 4096;
    c->seq_len = ctx_len > 0 ? ctx_len : default_ctx;
    if (c->seq_len > c->train_ctx && c->train_ctx > 0) c->seq_len = c->train_ctx;
    if (c->seq_len < 16) c->seq_len = 16;

    if (c->dim <= 0 || c->n_layers <= 0 || c->n_heads <= 0 || c->head_dim <= 0) {
        fprintf(stderr, "[!] incomplete model configuration (dim=%d layers=%d heads=%d)\n",
                c->dim, c->n_layers, c->n_heads);
        llm_mmap_close(&e->map);
        return false;
    }

    // ---- weight table ----
    e->weights.token_embd  = temb;
    e->weights.output_norm = find_tensor(e, "output_norm.weight");
    e->weights.output      = find_tensor(e, "output.weight");
    if (!e->weights.output) e->weights.output = temb;         // tied embeddings
    e->weights.layers = (LayerWeights*)calloc((size_t)c->n_layers, sizeof(LayerWeights));
    for (int l = 0; l < c->n_layers; l++) {
        LayerWeights* w = &e->weights.layers[l];
        w->attn_norm = find_layer_tensor(e, l, "attn_norm.weight");
        w->wq        = find_layer_tensor(e, l, "attn_q.weight");
        w->wk        = find_layer_tensor(e, l, "attn_k.weight");
        w->wv        = find_layer_tensor(e, l, "attn_v.weight");
        w->wo        = find_layer_tensor(e, l, "attn_output.weight");
        w->bq        = find_layer_tensor(e, l, "attn_q.bias");
        w->bk        = find_layer_tensor(e, l, "attn_k.bias");
        w->bv        = find_layer_tensor(e, l, "attn_v.bias");
        w->ffn_norm  = find_layer_tensor(e, l, "ffn_norm.weight");
        w->w_gate    = find_layer_tensor(e, l, "ffn_gate.weight");
        w->w_up      = find_layer_tensor(e, l, "ffn_up.weight");
        w->w_down    = find_layer_tensor(e, l, "ffn_down.weight");
        if (!w->wq || !w->wk || !w->wv || !w->wo || !w->w_gate || !w->w_up || !w->w_down) {
            fprintf(stderr, "[!] layer %d is missing tensors - unsupported architecture '%s'\n", l, c->arch);
            llm_mmap_close(&e->map);
            return false;
        }
        if (w->bq) c->use_qkv_bias = true;
    }

    // ---- tokenizer ----
    load_tokenizer(e);
    const GGUFKV* ct = kv_find(e, "tokenizer.chat_template");
    if (ct && ct->type == GGUF_TYPE_STRING) {
        uint64_t len; memcpy(&len, ct->val, 8);
        e->chat_template = (const char*)ct->val + 8;
        e->chat_template_len = (uint32_t)len;
    }

    // ---- runtime state ----
    RunState* s = &e->state;
    const int B = MAX_PREFILL_BATCH;
    const int q_dim = c->n_heads * c->head_dim, kv_dim = c->n_kv_heads * c->head_dim;
    s->batch  = B;
    s->kv_f16 = kv_f16;
    s->kv_elt = kv_f16 ? 2 : 4;
    s->x      = (float*)llm_aligned_alloc((size_t)B * c->dim * 4, 64);
    s->xb     = (float*)llm_aligned_alloc((size_t)B * c->dim * 4, 64);
    s->xb2    = (float*)llm_aligned_alloc((size_t)B * c->dim * 4, 64);
    s->hb     = (float*)llm_aligned_alloc((size_t)B * c->hidden_dim * 4, 64);
    s->hb2    = (float*)llm_aligned_alloc((size_t)B * c->hidden_dim * 4, 64);
    s->q      = (float*)llm_aligned_alloc((size_t)B * q_dim * 4, 64);
    s->k      = (float*)llm_aligned_alloc((size_t)B * kv_dim * 4, 64);
    s->v      = (float*)llm_aligned_alloc((size_t)B * kv_dim * 4, 64);
    s->att    = (float*)llm_aligned_alloc((size_t)c->n_heads * c->seq_len * 4, 64);
    s->logits = (float*)llm_aligned_alloc((size_t)c->vocab_size * 4, 64);

    // activation scratch: worst case q8_K is 292 bytes per 256 values
    const int maxcols = c->dim > c->hidden_dim ? c->dim : c->hidden_dim;
    const size_t act_row = ALIGN64((size_t)maxcols * 2 + 4096);
    s->act_row_bytes = act_row;
    s->actq = llm_aligned_alloc(act_row * (size_t)B, 64);

    const size_t kv_bytes = (size_t)c->n_layers * (size_t)c->seq_len * (size_t)kv_dim * s->kv_elt;
    s->key_cache   = llm_aligned_alloc(kv_bytes, 64);
    s->value_cache = llm_aligned_alloc(kv_bytes, 64);
    if (!s->key_cache || !s->value_cache) {
        fprintf(stderr, "[!] cannot allocate %.1f MB of KV cache - lower --ctx\n",
                (double)(kv_bytes * 2) / 1048576.0);
        llm_mmap_close(&e->map);
        return false;
    }
    memset(s->key_cache, 0, kv_bytes);
    memset(s->value_cache, 0, kv_bytes);

    build_rope_tables(e);

    if (threads <= 0) {
        threads = llm_num_physical_cores();
        if (threads < 1) threads = 1;
    }
    e->n_threads = threads;
    llm_pool_init(&e->pool, threads);

    sampler_defaults(&e->sampler);
    e->stats.load_ms = llm_time_ms() - t0;

    if (verbose) {
        char b1[32], b2[32];
        const GGUFTensor* probe = e->weights.layers[0].w_down;
        fprintf(stderr, "\n");
        fprintf(stderr, "  model         : %s (%s)\n", c->name, c->arch);
        fprintf(stderr, "  file          : %s  [%s, mmap zero-copy]\n", path,
                human_bytes_public(e->model_bytes, b1, sizeof(b1)));
        fprintf(stderr, "  quantization  : %s (layer weights)\n", ggml_type_name(probe->type));
        fprintf(stderr, "  dim/hidden    : %d / %d\n", c->dim, c->hidden_dim);
        fprintf(stderr, "  layers/heads  : %d / %d (kv %d, head_dim %d, %s)\n",
                c->n_layers, c->n_heads, c->n_kv_heads, c->head_dim,
                c->n_heads == c->n_kv_heads ? "MHA" : "GQA");
        fprintf(stderr, "  vocab / ctx   : %d / %d (trained %d)\n", c->vocab_size, c->seq_len, c->train_ctx);
        fprintf(stderr, "  rope          : %s base %.0f%s\n",
                c->rope_type == ROPE_NEOX ? "NeoX" : "normal", (double)c->rope_freq_base,
                c->rope_freq_scale != 1.0f ? " (scaled)" : "");
        fprintf(stderr, "  tokenizer     : %s, %d tokens, %d merges\n",
                e->tok.kind == TOK_SPM ? "SPM" : "BPE", e->tok.n_vocab, e->tok.n_merges);
        fprintf(stderr, "  kv cache      : %s, %s\n", kv_f16 ? "fp16" : "fp32",
                human_bytes_public(kv_bytes * 2, b2, sizeof(b2)));
        fprintf(stderr, "  threads / isa : %d / %s\n", e->n_threads, LLMK->name);
        fprintf(stderr, "  load time     : %.1f ms\n\n", e->stats.load_ms);
    }
    return true;
}

void engine_free(InferenceEngine* e) {
    llm_pool_free(&e->pool);
    llm_aligned_free(e->state.x);      llm_aligned_free(e->state.xb);
    llm_aligned_free(e->state.xb2);    llm_aligned_free(e->state.hb);
    llm_aligned_free(e->state.hb2);    llm_aligned_free(e->state.q);
    llm_aligned_free(e->state.k);      llm_aligned_free(e->state.v);
    llm_aligned_free(e->state.att);    llm_aligned_free(e->state.logits);
    llm_aligned_free(e->state.actq);
    llm_aligned_free(e->state.key_cache);
    llm_aligned_free(e->state.value_cache);
    llm_aligned_free(e->state.rope_cos);
    llm_aligned_free(e->state.rope_sin);
    free(e->weights.layers);
    free(e->tok.vocab); free(e->tok.scores); free(e->tok.types);
    free(e->tok.tok_hash); free(e->tok.tok_pool);
    free(e->tok.merges); free(e->tok.merge_hash);
    llm_mmap_close(&e->map);
}
