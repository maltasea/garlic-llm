// chat/clef.c on this machine (pc/clef_ref.py): clef.bin and a prompt's hidden states in, every question's logits out.
//   clef <clef.bin> <input.bin>    input: n_tokens, nq (i32); per question type, span start, end, n, then n x (start,
//                                  end) (i32); every option's lexical row (f32 x hidden); the hidden states (f32)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#include "../chat/clef.h"

static int get(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n; }

int main(int argc, char** argv) {
    Clef c;
    if (argc < 3 || clef_load(&c, argv[1])) return fprintf(stderr, "%s\n", argc < 3 ? "usage: clef bin input" : c.error), 1;
    FILE* f = fopen(argv[2], "rb");
    int hd[2];
    if (!f || !get(f, hd, 8)) return 1;
    int S = hd[0], nq = hd[1], no = 0;
    ClefQuestion* q = calloc(nq, sizeof(ClefQuestion));
    for (int i = 0; i < nq; i++) {
        int h[4];
        if (!get(f, h, 16)) return 1;
        q[i].type = h[0], q[i].span[0] = h[1], q[i].span[1] = h[2], q[i].n = h[3];
        q[i].opt = malloc(sizeof(int[2]) * h[3]);
        q[i].logit = malloc(sizeof(float) * h[3]);
        if (!get(f, q[i].opt, sizeof(int[2]) * h[3])) return 1;
        no += h[3];
    }
    float* lex = malloc(sizeof(float) * no * c.hidden);
    float* x = malloc(sizeof(float) * (size_t)S * c.hidden);
    if (!get(f, lex, sizeof(float) * no * c.hidden) || !get(f, x, sizeof(float) * (size_t)S * c.hidden)) return 1;
    for (int i = 0, o = 0; i < nq; o += q[i].n, i++) q[i].lex = lex + (size_t)o * c.hidden;
    clock_t t0 = clock();
    if (clef_begin(&c, S, q, nq)) return fprintf(stderr, "%s\n", c.error), 1;
    int D = c.hidden, W = c.width;
    int8_t* q8 = NULL;   // CLEF_Q8=1: the projection as the GPU does it (clef_memory_q8, mm_q8_rows), here on the CPU
    uint16_t* d8 = NULL;
    float* y = NULL;
    if (getenv("CLEF_Q8")) {
        q8 = malloc((size_t)W * D), d8 = malloc(sizeof(uint16_t) * W * (D / 32)), y = malloc(sizeof(float) * 32 * W);
        if (clef_memory_q8(&c, q8, d8)) return 1;
    }
    for (int p = 0; p < S; p += 32) {
        int n = S - p < 32 ? S - p : 32;
        const float* xp = x + (size_t)p * D;
        for (int r = 0; q8 && r < n; r++)
            for (int o = 0; o < W; o++) {
                double s = 0;
                for (int b = 0; b < D / 32; b++) {
                    uint16_t h = d8[(size_t)o * (D / 32) + b];
                    double dv = h & 0x7C00 ? ldexp(1.0 + (h & 0x3FF) / 1024.0, ((h >> 10) & 31) - 15) : 0;
                    double t = 0;
                    for (int k = 0; k < 32; k++) t += q8[(size_t)o * D + b * 32 + k] * (double)xp[(size_t)r * D + b * 32 + k];
                    s += t * dv;
                }
                y[(size_t)r * W + o] = (float)s;
            }
        clef_rows(&c, xp, y, n, p);
    }
    clock_t t1 = clock();
    if (clef_decide(&c, q, nq)) return fprintf(stderr, "%s\n", c.error), 1;
    clock_t t2 = clock();
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < q[i].n; j++) printf("%.7g%c", q[i].logit[j], j + 1 < q[i].n ? ' ' : '\n');
    fprintf(stderr, "rows %.3f s, decide %.3f s\n", (double)(t1 - t0) / CLOCKS_PER_SEC, (double)(t2 - t1) / CLOCKS_PER_SEC);
    return 0;
}
