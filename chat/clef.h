// Clef-Flash's joint schema head (Cloudflare's joint_schema_model.py JointSchemaHead) on the CPU, from clef.bin
// (pc/convert_clef.py): one logit per allowed option of every question, from the backbone's final-norm hidden states
// of the whole prompt. Plain C, no console calls (tests/clef.c runs it on this machine).
#ifndef CHAT_CLEF_H
#define CHAT_CLEF_H

#include <stdint.h>

typedef struct {
    const uint16_t *in_w, *in_b, *out_w, *out_b;   // nn.MultiheadAttention: q | k | v rows, then out_proj (bf16)
} ClefMha;

typedef struct {
    const uint16_t *w, *b;   // a LayerNorm's weight and bias, or a Linear's weight [out][in] and bias (b: NULL = none)
} ClefLin;

typedef struct {
    ClefLin query_norm, memory_norm, ff_norm, ff1, ff2;
    ClefMha attn;
} ClefEvidence;

typedef struct {
    ClefLin norm1, norm2, norm3, lin1, lin2;
    ClefMha self_attn, cross_attn;
} ClefDecoder;

typedef struct {
    uint32_t hidden, width, routing, layers, heads, ff;
    float prior_scale, joint_scale, gate;   // exp(min(log scale, log 100)), and sigmoid(residual_gate)
    uint16_t* blob;
    ClefLin hidden_norm, memory, question, option_question, global_proj, option_context, option_lexical, type_emb;
    ClefEvidence* evidence;
    ClefLin option_summary_norm, field_norm, option_norm, scorer0, scorer3;
    ClefDecoder* layer;
    // the prompt (clef_begin .. clef_decide)
    int n_tokens, n_slots, seen;
    int32_t* slot_of;   // per position: the span it is in (-1: none)
    float* acc;         // per span: the sum of its normalized hidden states (hidden each)
    float* glob;        // the last position's normalized hidden state
    float *mem, *z;     // per position: memory_projection of it (width), and that LayerNorm'd without weights
    float *msum, *mbias;  // clef_memory_q8: its matrix's row sums, and memory_projection of hidden_norm's bias (width)
    char error[160];
} Clef;

typedef struct {
    int type;           // 0 noul, 1 choice, 2 score (joint_schema_model.py QUESTION_TYPES)
    int span[2];        // the instruction's tokens [start, end)
    int n;              // options
    int (*opt)[2];      // each option's tokens [start, end)
    const float* lex;   // n x hidden: the mean of each option's tokens' output embedding (lm_head) rows
    float* logit;       // n: out
} ClefQuestion;

// 0 = loaded (else c->error)
int clef_load(Clef* c, const char* path);
void clef_free(Clef* c);
// A prompt of n_tokens positions whose spans are the questions' and their options': 0 = ready for its rows
int clef_begin(Clef* c, int n_tokens, const ClefQuestion* q, int nq);
// memory_projection with hidden_norm's weight folded in, W diag(g), in q8 (int8 [width][hidden], fp16 scales
// [width][hidden / 32], as llama.cpp's Q8_0): for the GPU to give clef_rows y = that times each row. 0 = done
int clef_memory_q8(Clef* c, int8_t* q, uint16_t* d);
// The final-norm hidden states of positions pos0 .. pos0 + n - 1 (n rows of hidden floats), in order; y: the q8
// matrix of clef_memory_q8 times them (n rows of width floats), NULL = memory_projection here
void clef_rows(Clef* c, const float* x, const float* y, int n, int pos0);
// After every position's row: each question's logits. 0 = done
int clef_decide(Clef* c, ClefQuestion* q, int nq);

#endif
