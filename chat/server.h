// The OpenAI-compatible API server (server mode, L3): /v1/models and /v1/chat/completions over the console's LAN,
// one request at a time, in the app's main thread.
#pragma once
#include <stdint.h>

#include "engine.h"
#include "tokenizer.h"

#if defined(GARLIC_CLEF)
#define MODEL_ID "clef-flash-artemis"   // Garlic Clef: its only model, the folder MODELS_DIR/MODEL_ID
#elif defined(GARLIC_4B)
#define MODEL_ID "qwen3.5-4b"           // the built-in model (the package's idx files)
#else
#define MODEL_ID "qwen3.5-9b"
#endif
#ifndef MODELS_DIR                      // (tests/run.py builds the server with a folder of its own)
#define MODELS_DIR "/data/models"       // more models: a folder each (model.idx, weights, mtp.idx, tokenizer.bin)
#endif
#define SERVER_PORT 8080
#define SERVER_MAX_BODY (2u << 20)      // the longest accepted request body; longer is 400

typedef struct {
    int busy;                           // 1 while a request is being answered
    int served;                         // requests answered since server mode began
    int port;                           // SERVER_PORT
    char ip[16];                        // the console's IPv4 address, "" when it cannot be read
} ServerStatus;

typedef struct ServerConfig {
    Engine* eng;                        // the loaded model; its ctx_limit is the one enforced
    const Tokenizer* tok;
    uint32_t im_start, im_end;          // the model's chat-template tokens
    uint32_t think, think_end;          // the model's think / end-of-think tokens (0: no think block)
    uint32_t bos;                       // the token every prompt starts with (LFM2), 0 = none
    int think_last;                     // LFM2: "<think></think>\n" on the new turn only (Qwen3.5: every turn)
    int max_reply;                      // default completion length when the request gives none
    int (*encode)(uint32_t* ids, int n, int max, const char* text);  // appends text's tokens, returns the new count
    int (*frame)(void* user, const ServerStatus* st);                // returns 1 to leave server mode
    void* user;
    uint64_t snap;                      // GPU memory for engine_state_copy, 0 = none: the state before the last
                                        // prompt's last token, for a next prompt that shares that much with the cache
    char model[64];                     // the loaded model's id: MODEL_ID or a folder's name
    int (*load)(struct ServerConfig* cfg, const char* id);   // another model (sets eng, snap, model); 0 = done
    // the embedding model next to it (/v1/embeddings), "" = none: embed writes the L2-normalised vector of text
    // (embed_dim floats) and its token count; 0 = done
    char embed_model[64];
    int embed_dim;
    int (*embed)(struct ServerConfig* cfg, const char* text, float* out, int* tokens);
    // the reranker next to it (/v1/rerank), "" = none: rerank writes how well document answers query (0..1) and its
    // token count; 0 = done
    char rerank_model[64];
    int (*rerank)(struct ServerConfig* cfg, const char* query, const char* document, float* score, int* tokens);
} ServerConfig;

// Garlic Clef: the head of model id (MODELS_DIR/id/clef.bin), and its memory projection in the engine's GPU block (q8,
// Engine.rows_mat) for the prompt's rows; before engine_ctx. 0 = done (else the projection runs on the CPU)
int server_clef_init(ServerConfig* cfg, const char* id);

// Listens on 0.0.0.0:SERVER_PORT until frame asks to leave (0), or -1 when it cannot listen (cfg->eng->error).
// Calls engine_reset before listening; keeps nothing after it returns.
int server_run(ServerConfig* cfg);
