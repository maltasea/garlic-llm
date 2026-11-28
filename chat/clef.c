// Clef-Flash's joint schema head on the CPU (clef.h), as joint_schema_model.py JointSchemaHead.forward, in f32 from
// the bf16 weights. The cross-attention over the prompt goes through the queries: a head's scores are
// (Wk_h^T q_h) . m_j (the key bias only shifts them all) and its output is Wv_h (sum_j a_j m_j) + bv_h, so the
// prompt's rows are never projected to keys and values; a LayerNorm'd memory (the evidence layers) is g * z_j + b
// with z_j the row normalized without weights, kept once for all layers.
#include "clef.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define EPS 1e-5f     // nn.LayerNorm's default, every norm of the head
#define QCHUNK 8      // cross-attention queries per pass over the prompt

typedef float v8 __attribute__((vector_size(32)));

static float bf(uint16_t u) {
    uint32_t x = (uint32_t)u << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static void to_f32(const uint16_t* w, int n, float* out) {
    for (int i = 0; i < n; i++) {
        uint32_t x = (uint32_t)w[i] << 16;
        memcpy(out + i, &x, 4);
    }
}

// a . b, n a multiple of 8
static float dot(const float* a, const float* b, int n) {
    v8 s = {0}, t = {0};
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        v8 x, y, u, v;
        memcpy(&x, a + i, 32), memcpy(&y, b + i, 32), memcpy(&u, a + i + 8, 32), memcpy(&v, b + i + 8, 32);
        s += x * y, t += u * v;
    }
    for (; i < n; i += 8) {
        v8 x, y;
        memcpy(&x, a + i, 32), memcpy(&y, b + i, 32);
        s += x * y;
    }
    s += t;
    return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

static void axpy(float a, const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}

static float wrow[16384];   // one weight row in f32 (the widest input: the scorer's 4 x width)

// y[r] (+)= W x[r] + b for n rows; W [out][in]
static void lin(const ClefLin* L, const float* x, int n, int in, int out, float* y, int add) {
    for (int o = 0; o < out; o++) {
        to_f32(L->w + (size_t)o * in, in, wrow);
        float b = L->b ? bf(L->b[o]) : 0.0f;
        for (int r = 0; r < n; r++) {
            float v = b + dot(wrow, x + (size_t)r * in, in);
            y[(size_t)r * out + o] = add ? y[(size_t)r * out + o] + v : v;
        }
    }
}

// LayerNorm of n rows of w floats (L NULL: no weight, no bias)
static void norm(const ClefLin* L, const float* x, int n, int w, float* y) {
    for (int r = 0; r < n; r++) {
        const float* a = x + (size_t)r * w;
        float* b = y + (size_t)r * w;
        double m = 0, v = 0;
        for (int k = 0; k < w; k++) m += a[k];
        m /= w;
        for (int k = 0; k < w; k++) v += (a[k] - m) * (a[k] - m);
        float s = (float)(1.0 / sqrt(v / w + EPS));
        for (int k = 0; k < w; k++) {
            float t = (float)(a[k] - m) * s;
            b[k] = L ? t * bf(L->w[k]) + bf(L->b[k]) : t;
        }
    }
}

static float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678f)); }

static void softmax(float* x, int n) {
    float top = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++) top = x[i] > top ? x[i] : top;
    for (int i = 0; i < n; i++) sum += x[i] = expf(x[i] - top);
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static float l2(const float* x, int n) { return sqrtf(dot(x, x, n)); }

// nn.MultiheadAttention(xq, xkv, xkv) for a few rows each: out (nq x W)
static void mha(const Clef* c, const ClefMha* a, const float* xq, int nq, const float* xkv, int nkv, float* out) {
    int W = c->width, H = c->heads, dh = W / H;
    float* q = malloc(sizeof(float) * ((size_t)nq * W * 2 + (size_t)nkv * W * 2 + nkv));
    float *k = q + (size_t)nq * W, *v = k + (size_t)nkv * W, *o = v + (size_t)nkv * W, *s = o + (size_t)nq * W;
    ClefLin wq = {a->in_w, a->in_b}, wk = {a->in_w + (size_t)W * W, a->in_b + W};
    ClefLin wv = {a->in_w + (size_t)2 * W * W, a->in_b + 2 * W}, wo = {a->out_w, a->out_b};
    lin(&wq, xq, nq, W, W, q, 0), lin(&wk, xkv, nkv, W, W, k, 0), lin(&wv, xkv, nkv, W, W, v, 0);
    float scale = 1.0f / sqrtf((float)dh);
    memset(o, 0, sizeof(float) * nq * W);
    for (int i = 0; i < nq; i++)
        for (int h = 0; h < H; h++) {
            for (int j = 0; j < nkv; j++) s[j] = dot(q + (size_t)i * W + h * dh, k + (size_t)j * W + h * dh, dh) * scale;
            softmax(s, nkv);
            for (int j = 0; j < nkv; j++) axpy(s[j], v + (size_t)j * W + h * dh, o + (size_t)i * W + h * dh, dh);
        }
    lin(&wo, o, nq, W, W, out, 0);
    free(q);
}

// out (+)= nn.MultiheadAttention(xq, M, M) over the prompt's rows, M_j = mem_j, or g * mem_j + b with ln (its weight
// and bias): through the queries, QCHUNK at a time
static void cross(const Clef* c, const ClefMha* a, const float* xq, int nq, const float* mem, const ClefLin* ln,
                  float* out, int add) {
    int W = c->width, H = c->heads, dh = W / H, S = c->n_tokens;
    float* q = malloc(sizeof(float) * ((size_t)nq * W * 2 + (size_t)QCHUNK * H * W * 2 + (size_t)QCHUNK * H * S));
    float *o = q + (size_t)nq * W, *u = o + (size_t)nq * W, *mb = u + (size_t)QCHUNK * H * W, *s = mb + (size_t)QCHUNK * H * W;
    ClefLin wq = {a->in_w, a->in_b}, wo = {a->out_w, a->out_b};
    const uint16_t *wk = a->in_w + (size_t)W * W, *wv = a->in_w + (size_t)2 * W * W, *bv = a->in_b + 2 * W;
    lin(&wq, xq, nq, W, W, q, 0);
    float scale = 1.0f / sqrtf((float)dh);
    for (int i0 = 0; i0 < nq; i0 += QCHUNK) {
        int m = nq - i0 < QCHUNK ? nq - i0 : QCHUNK;
        memset(u, 0, sizeof(float) * m * H * W);
        for (int d = 0; d < W; d++) {   // u[i][h] = Wk_h^T q_h (times g), scaled
            to_f32(wk + (size_t)d * W, W, wrow);
            for (int i = 0; i < m; i++) axpy(q[(size_t)(i0 + i) * W + d] * scale, wrow, u + ((size_t)i * H + d / dh) * W, W);
        }
        if (ln)
            for (int r = 0; r < m * H; r++)
                for (int k = 0; k < W; k++) u[(size_t)r * W + k] *= bf(ln->w[k]);
        for (int j = 0; j < S; j++)
            for (int r = 0; r < m * H; r++) s[(size_t)r * S + j] = dot(u + (size_t)r * W, mem + (size_t)j * W, W);
        for (int r = 0; r < m * H; r++) softmax(s + (size_t)r * S, S);
        memset(mb, 0, sizeof(float) * m * H * W);
        for (int j = 0; j < S; j++)
            for (int r = 0; r < m * H; r++) axpy(s[(size_t)r * S + j], mem + (size_t)j * W, mb + (size_t)r * W, W);
        if (ln)
            for (int r = 0; r < m * H; r++)
                for (int k = 0; k < W; k++) mb[(size_t)r * W + k] = mb[(size_t)r * W + k] * bf(ln->w[k]) + bf(ln->b[k]);
        for (int d = 0; d < W; d++) {   // o[i][d] = Wv_d . mbar[i][head of d] + bv_d
            to_f32(wv + (size_t)d * W, W, wrow);
            for (int i = 0; i < m; i++)
                o[(size_t)(i0 + i) * W + d] = dot(wrow, mb + ((size_t)i * H + d / dh) * W, W) + bf(bv[d]);
        }
    }
    lin(&wo, o, nq, W, W, out, add);
    free(q);
}

// x += Linear2(GELU(Linear1(LayerNorm(x))))
static void feedforward(const Clef* c, const ClefLin* n, const ClefLin* l1, const ClefLin* l2, float* x, int rows) {
    int W = c->width, F = c->ff;
    float* t = malloc(sizeof(float) * ((size_t)rows * W + (size_t)rows * F));
    float* h = t + (size_t)rows * W;
    norm(n, x, rows, W, t);
    lin(l1, t, rows, W, F, h, 0);
    for (size_t i = 0; i < (size_t)rows * F; i++) h[i] = gelu(h[i]);
    lin(l2, h, rows, F, W, x, 1);
    free(t);
}

// ---- loading ---------------------------------------------------------------------------------------------------

typedef struct {
    uint16_t* p;
    size_t left;
} Cursor;

static const uint16_t* take(Cursor* k, size_t n) {
    if (n > k->left) return NULL;
    const uint16_t* p = k->p;
    k->p += n, k->left -= n;
    return p;
}

int clef_load(Clef* c, const char* path) {
    memset(c, 0, sizeof(*c));
    int f = open(path, O_RDONLY);
    if (f < 0) {
        snprintf(c->error, sizeof(c->error), "no %s", path);
        return -1;
    }
    uint8_t h[40];
    off_t size = lseek(f, 0, SEEK_END);
    lseek(f, 0, SEEK_SET);
    if (read(f, h, 40) != 40 || memcmp(h, "PCLF", 4)) {
        close(f);
        snprintf(c->error, sizeof(c->error), "%s is not a clef.bin", path);
        return -1;
    }
    float sc[3];
    memcpy(&c->hidden, h + 4, 24), memcpy(sc, h + 28, 12);
    c->prior_scale = expf(fminf(sc[0], logf(100.0f)));
    c->joint_scale = expf(fminf(sc[1], logf(100.0f)));
    c->gate = 1.0f / (1.0f + expf(-sc[2]));
    size_t n = (size_t)(size - 40) / 2;
    c->blob = malloc(n * 2);
    size_t got = 0;
    while (c->blob && got < n * 2) {
        ssize_t r = read(f, (uint8_t*)c->blob + got, n * 2 - got > (1 << 26) ? 1 << 26 : n * 2 - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(f);
    if (!c->blob || got != n * 2 || c->width > 4096 || c->hidden > 4096 || c->ff > 4096 || !c->heads ||
        c->width % c->heads || c->width % 16 || c->hidden % 16) {
        free(c->blob);
        snprintf(c->error, sizeof(c->error), "cannot read %s", path);
        c->blob = NULL;
        return -1;
    }
    size_t D = c->hidden, W = c->width, F = c->ff;
    Cursor k = {c->blob, n};
#define LN(x, n) ((x).w = take(&k, n), (x).b = take(&k, n))
#define LIN(x, i, o) ((x).w = take(&k, (size_t)(i) * (o)), (x).b = take(&k, o))
#define PROJ(x, i, o) ((x).w = take(&k, (size_t)(i) * (o)), (x).b = NULL)
#define MHA(x) ((x).in_w = take(&k, 3 * W * W), (x).in_b = take(&k, 3 * W), (x).out_w = take(&k, W * W), \
                (x).out_b = take(&k, W))
    LN(c->hidden_norm, D);
    PROJ(c->memory, D, W), PROJ(c->question, D, W), PROJ(c->option_question, D, W), PROJ(c->global_proj, D, W);
    PROJ(c->option_context, D, W), PROJ(c->option_lexical, D, W);
    PROJ(c->type_emb, W, 3);
    c->evidence = calloc(c->routing, sizeof(ClefEvidence));
    c->layer = calloc(c->layers, sizeof(ClefDecoder));
    for (uint32_t i = 0; c->evidence && i < c->routing; i++) {
        ClefEvidence* e = &c->evidence[i];
        LN(e->query_norm, W), LN(e->memory_norm, W), MHA(e->attn), LN(e->ff_norm, W), LIN(e->ff1, W, F), LIN(e->ff2, F, W);
    }
    LN(c->option_summary_norm, W);
    for (uint32_t i = 0; c->layer && i < c->layers; i++) {
        ClefDecoder* d = &c->layer[i];
        LN(d->norm1, W), LN(d->norm2, W), LN(d->norm3, W), MHA(d->self_attn), MHA(d->cross_attn);
        LIN(d->lin1, W, F), LIN(d->lin2, F, W);
    }
    LN(c->field_norm, W), LN(c->option_norm, W), LIN(c->scorer0, 4 * W, W), LIN(c->scorer3, W, 1);
#undef LN
#undef LIN
#undef PROJ
#undef MHA
    if (!c->evidence || !c->layer || !c->scorer3.b || k.left) {
        snprintf(c->error, sizeof(c->error), "%s: %zu values %s", path, k.left, c->scorer3.b ? "too many" : "missing");
        clef_free(c);
        return -1;
    }
    return 0;
}

void clef_free(Clef* c) {
    free(c->blob), free(c->evidence), free(c->layer), free(c->slot_of), free(c->acc), free(c->mem), free(c->msum);
    memset(c, 0, sizeof(*c));
}

// ---- a prompt ----------------------------------------------------------------------------------------------------

int clef_begin(Clef* c, int n_tokens, const ClefQuestion* q, int nq) {
    free(c->slot_of), free(c->acc), free(c->mem);
    c->slot_of = NULL, c->acc = c->mem = NULL;
    int slots = 0;
    for (int i = 0; i < nq; i++) slots += 1 + q[i].n;
    c->n_tokens = n_tokens, c->n_slots = slots, c->seen = 0;
    c->slot_of = malloc(sizeof(int32_t) * n_tokens);
    c->acc = calloc((size_t)(slots + 1) * c->hidden, sizeof(float));
    c->mem = malloc(sizeof(float) * (size_t)n_tokens * c->width * 2);
    if (!c->slot_of || !c->acc || !c->mem) {
        snprintf(c->error, sizeof(c->error), "out of memory (%d positions)", n_tokens);
        return -1;
    }
    c->glob = c->acc + (size_t)slots * c->hidden, c->z = c->mem + (size_t)n_tokens * c->width;
    for (int p = 0; p < n_tokens; p++) c->slot_of[p] = -1;
    for (int i = 0, s = 0; i < nq; s += 1 + q[i].n, i++)
        for (int o = -1; o < q[i].n; o++) {
            const int* sp = o < 0 ? q[i].span : q[i].opt[o];
            if (sp[0] < 0 || sp[1] > n_tokens || sp[0] >= sp[1]) {
                snprintf(c->error, sizeof(c->error), "question %d: an empty span", i + 1);
                return -1;
            }
            for (int p = sp[0]; p < sp[1]; p++) c->slot_of[p] = s + 1 + o;
        }
    return 0;
}

static uint16_t half(float f) {   // fp32 -> fp16, round to nearest (|f| < 65504; below 2^-14 to 0)
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = x >> 16 & 0x8000u, e = x >> 23 & 255;
    if (e < 113) return (uint16_t)s;
    uint32_t m = (x & 0x7FFFFFu) + 0x1000u;   // (a carry into the exponent is the right rounding)
    return (uint16_t)(s | (((e - 112) << 10) + (m >> 13)));
}

int clef_memory_q8(Clef* c, int8_t* q, uint16_t* d) {
    int D = c->hidden, W = c->width, nb = D / 32;
    free(c->msum);
    c->msum = malloc(sizeof(float) * 2 * W);
    if (!c->msum) return -1;
    c->mbias = c->msum + W;
    for (int o = 0; o < W; o++) {
        const uint16_t* w = c->memory.w + (size_t)o * D;
        float* row = wrow;
        double sum = 0, bias = 0;
        for (int k = 0; k < D; k++) row[k] = bf(w[k]) * bf(c->hidden_norm.w[k]), bias += (double)bf(w[k]) * bf(c->hidden_norm.b[k]);
        for (int b = 0; b < nb; b++) {   // Q8_0: d = max |w| / 127, q = round(w / d)
            float top = 0;
            for (int k = 0; k < 32; k++) top = fmaxf(top, fabsf(row[b * 32 + k]));
            uint16_t h = half(top / 127.0f);
            float dv;
            uint32_t f = h & 0x7C00u ? ((h & 0x8000u) << 16) | ((((h >> 10) & 31) + 112u) << 23) | ((h & 0x3FFu) << 13) : 0;
            memcpy(&dv, &f, 4);
            d[(size_t)o * nb + b] = h;
            for (int k = 0; k < 32; k++) {
                int v = dv > 0 ? (int)lrintf(row[b * 32 + k] / dv) : 0;
                v = v > 127 ? 127 : v < -127 ? -127 : v;
                q[(size_t)o * D + b * 32 + k] = (int8_t)v;
                sum += v * (double)dv;   // (the row sum of the matrix the GPU has)
            }
        }
        c->msum[o] = (float)sum, c->mbias[o] = (float)bias;
    }
    return 0;
}

void clef_rows(Clef* c, const float* x, const float* y, int n, int pos0) {
    int D = c->hidden, W = c->width;
    float* t = malloc(sizeof(float) * (size_t)n * D);
    if (!t || pos0 < 0 || pos0 + n > c->n_tokens || (y && !c->msum)) {
        free(t);
        return;
    }
    float* m = c->mem + (size_t)pos0 * W;
    if (y) {   // LayerNorm(x) = g (x - mean) / sd + b: memory = (y - mean * rowsum) / sd + W b
        for (int r = 0; r < n; r++) {
            const float* a = x + (size_t)r * D;
            double mu = 0, v = 0;
            for (int k = 0; k < D; k++) mu += a[k];
            mu /= D;
            for (int k = 0; k < D; k++) v += (a[k] - mu) * (a[k] - mu);
            float inv = (float)(1.0 / sqrt(v / D + EPS));
            for (int o = 0; o < W; o++)
                m[(size_t)r * W + o] = (y[(size_t)r * W + o] - (float)mu * c->msum[o]) * inv + c->mbias[o];
        }
    } else {
        norm(&c->hidden_norm, x, n, D, t);
        lin(&c->memory, t, n, D, W, m, 0);
    }
    norm(NULL, m, n, W, c->z + (size_t)pos0 * W);
    for (int r = 0; r < n; r++) {   // the spans' rows, and the last one, normalized as they are needed
        int p = pos0 + r, s = c->slot_of[p];
        if (s < 0 && p != c->n_tokens - 1) continue;
        if (y) norm(&c->hidden_norm, x + (size_t)r * D, 1, D, t + (size_t)r * D);
        if (s >= 0) axpy(1.0f, t + (size_t)r * D, c->acc + (size_t)s * D, D);
        if (p == c->n_tokens - 1) memcpy(c->glob, t + (size_t)r * D, sizeof(float) * D);
    }
    c->seen += n;
    free(t);
}

int clef_decide(Clef* c, ClefQuestion* q, int nq) {
    int D = c->hidden, W = c->width, no = 0;
    if (c->seen != c->n_tokens) {
        snprintf(c->error, sizeof(c->error), "%d of %d positions' hidden states", c->seen, c->n_tokens);
        return -1;
    }
    for (int i = 0; i < nq; i++) no += q[i].n;
    size_t need = (size_t)nq * D + (size_t)no * D * 2 + (size_t)no * W * 4 + (size_t)nq * W * 4 + 5 * (size_t)W + D;
    float* qv = calloc(need, sizeof(float));
    if (!qv) {
        snprintf(c->error, sizeof(c->error), "out of memory");
        return -1;
    }
    float *ctx = qv + (size_t)nq * D, *lex = ctx + (size_t)no * D, *opt = lex + (size_t)no * D;
    float *t = opt + (size_t)no * W, *t2 = t + (size_t)no * W, *t3 = t2 + (size_t)no * W;
    float *field = t3 + (size_t)no * W, *base = field + (size_t)nq * W, *f1 = base + (size_t)nq * W;
    float *f2 = f1 + (size_t)nq * W, *g = f2 + (size_t)nq * W, *feat = g + W, *anchor = feat + 4 * W;
    // the spans' means, the options' lexical rows
    for (int i = 0, s = 0, o = 0; i < nq; s += 1 + q[i].n, i++) {
        float inv = 1.0f / (float)(q[i].span[1] - q[i].span[0]);
        for (int k = 0; k < D; k++) qv[(size_t)i * D + k] = c->acc[(size_t)s * D + k] * inv;
        for (int j = 0; j < q[i].n; j++, o++) {
            inv = 1.0f / (float)(q[i].opt[j][1] - q[i].opt[j][0]);
            for (int k = 0; k < D; k++) ctx[(size_t)o * D + k] = c->acc[(size_t)(s + 1 + j) * D + k] * inv;
            memcpy(lex + (size_t)o * D, q[i].lex + (size_t)j * D, sizeof(float) * D);
        }
    }
    // option queries, routed through the evidence
    lin(&c->option_context, ctx, no, D, W, opt, 0);
    lin(&c->option_lexical, lex, no, D, W, opt, 1);
    for (int i = 0, o = 0; i < nq; i++) {
        lin(&c->option_question, qv + (size_t)i * D, 1, D, W, g, 0);
        for (int j = 0; j < q[i].n; j++, o++) axpy(1.0f, g, opt + (size_t)o * W, W);
    }
    for (uint32_t l = 0; l < c->routing; l++) {
        const ClefEvidence* e = &c->evidence[l];
        norm(&e->query_norm, opt, no, W, t);
        cross(c, &e->attn, t, no, c->z, &e->memory_norm, opt, 1);
        feedforward(c, &e->ff_norm, &e->ff1, &e->ff2, opt, no);
    }
    // fields: the question, its options' summary, the whole prompt, the type
    lin(&c->question, qv, nq, D, W, base, 0);
    lin(&c->global_proj, c->glob, 1, D, W, g, 0);
    for (int i = 0, o = 0; i < nq; o += q[i].n, i++) {
        const float* b = base + (size_t)i * W;
        float* w = t2;
        for (int j = 0; j < q[i].n; j++) w[j] = dot(opt + (size_t)(o + j) * W, b, W) / sqrtf((float)W);
        softmax(w, q[i].n);
        float* sum = t + (size_t)i * W;
        memset(sum, 0, sizeof(float) * W);
        for (int j = 0; j < q[i].n; j++) axpy(w[j], opt + (size_t)(o + j) * W, sum, W);
    }
    norm(&c->option_summary_norm, t, nq, W, field);
    for (int i = 0; i < nq; i++) {
        int ty = q[i].type < 0 || q[i].type > 2 ? 0 : q[i].type;
        for (int k = 0; k < W; k++)
            field[(size_t)i * W + k] += base[(size_t)i * W + k] + g[k] + bf(c->type_emb.w[(size_t)ty * W + k]);
    }
    for (uint32_t l = 0; l < c->layers; l++) {   // TransformerDecoderLayer, norm_first
        const ClefDecoder* d = &c->layer[l];
        norm(&d->norm1, field, nq, W, f1);
        mha(c, &d->self_attn, f1, nq, f1, nq, f2);
        axpy(1.0f, f2, field, nq * W);
        norm(&d->norm2, field, nq, W, f1);
        cross(c, &d->cross_attn, f1, nq, c->mem, NULL, field, 1);
        feedforward(c, &d->norm3, &d->lin1, &d->lin2, field, nq);
    }
    norm(&c->field_norm, field, nq, W, f1);
    norm(&c->option_norm, opt, no, W, t3);
    // the logits: lexical prior + gate * (scaled cosine + residual scorer)
    for (int i = 0, o = 0; i < nq; i++) {
        const float* f = f1 + (size_t)i * W;
        for (int k = 0; k < D; k++) anchor[k] = qv[(size_t)i * D + k] + c->glob[k];
        float an = fmaxf(l2(anchor, D), 1e-12f), fn = l2(f, W);
        for (int j = 0; j < q[i].n; j++, o++) {
            const float* x = lex + (size_t)o * D;
            const float* op = t3 + (size_t)o * W;
            float prior = c->prior_scale * dot(x, anchor, D) / (fmaxf(l2(x, D), 1e-12f) * an);
            float cosine = dot(f, op, W) / fmaxf(fn * l2(op, W), 1e-8f);
            for (int k = 0; k < W; k++)
                feat[k] = f[k], feat[W + k] = op[k], feat[2 * W + k] = f[k] * op[k], feat[3 * W + k] = fabsf(f[k] - op[k]);
            lin(&c->scorer0, feat, 1, 4 * W, W, t2, 0);
            for (int k = 0; k < W; k++) t2[k] = gelu(t2[k]);
            float residual;
            lin(&c->scorer3, t2, 1, W, 1, &residual, 0);
            q[i].logit[j] = prior + c->gate * (c->joint_scale * cosine + residual);
        }
    }
    free(qv);
    return 0;
}
