// chat/tokenizer.c on this machine (tests/run.py): tok <tokenizer.bin>, the texts on stdin with a NUL after each;
// a line of ids per text, "! " before it when the ids' bytes are not the text's.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer.h"

#define MAX (8 << 20)

int main(int argc, char** argv) {
    FILE* f = argc > 1 ? fopen(argv[1], "rb") : NULL;
    uint8_t* data = malloc(64 << 20);
    Tokenizer t;
    if (!f || tok_load(&t, data, fread(data, 1, 64 << 20, f))) return fprintf(stderr, "tok: no tokenizer\n"), 2;
    char* in = malloc(MAX + 1);
    uint32_t* ids = malloc(MAX * sizeof(uint32_t));
    size_t n = fread(in, 1, MAX, stdin);
    in[n] = 0;
    for (char* text = in; text < in + n; text += strlen(text) + 1) {
        int count = tok_encode(&t, text, ids, MAX);
        size_t at = 0, len = strlen(text);
        int same = 1;
        for (int i = 0; i < count; i++) {
            const uint8_t* piece = NULL;
            size_t l = (size_t)tok_piece(&t, ids[i], &piece);
            same = same && l && at + l <= len && !memcmp(text + at, piece, l);
            at += l;
        }
        if (!same || at != len) printf("! ");
        for (int i = 0; i < count; i++) printf(i ? " %u" : "%u", ids[i]);
        printf("\n");
    }
    return 0;
}
