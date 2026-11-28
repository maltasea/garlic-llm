// Garlic LLM: Qwen3.5 on the PS4's own GPU, served over the LAN as an OpenAI-compatible API (server.c). This file
// is the console side: log, screen, start-up; the screens are drawn by ui.c.
// The model weights live in /data (see model.idx); GPU code, tokenizer and fonts are in the package's assets.

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <dirent.h>
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>
#include <orbis/SystemService.h>
#include <orbis/VideoOut.h>
#include <orbis/libkernel.h>

#include "engine.h"
#include "server.h"
#include "tokenizer.h"
#include "ui.h"

#define ASSETS "/app0/assets"
#define THINK 248068u           // Qwen3.5 <think> and </think>: an empty block = answer without thinking
#define THINK_END 248069u
#define MAX_REPLY 3000
// One log per app (so that opening the other app does not lose this one's log), and the one before it
#if defined(GARLIC_CLEF)
#define LOG_NAME "/data/ps4ai_log_clef"
#elif defined(GARLIC_4B)
#define LOG_NAME "/data/ps4ai_log_4b"
#else
#define LOG_NAME "/data/ps4ai_log"
#endif
#define LOG_FILE LOG_NAME ".txt"
#define LOG_PREV LOG_NAME "_prev.txt"

uint32_t* back;

// Log to the kernel log and to LOG_FILE (synced every line, so it survives a crash; read it over FTP).
void say(const char* fmt, ...) {   // a line in the log, with the seconds since the app started
    char buf[420];
    int h = snprintf(buf, 32, "[garlic %8.3f] ", sceKernelGetProcessTime() / 1e6);
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + h, sizeof(buf) - h - 2, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n > (int)sizeof(buf) - h - 3) n = sizeof(buf) - h - 3;   // (a line cut short: what vsnprintf wrote)
    buf[h + n] = '\n';
    buf[h + n + 1] = 0;
    sceKernelDebugOutText(0, buf);
    int f = open(LOG_FILE, O_WRONLY | O_CREAT | O_APPEND, 0666);
    if (f >= 0) {
        write(f, buf, h + n + 1);
        fsync(f);
        close(f);
    }
}

uint8_t* read_all(const char* path, size_t* size) {
    int f = open(path, O_RDONLY);
    if (f < 0) return NULL;
    off_t n = lseek(f, 0, SEEK_END);
    lseek(f, 0, SEEK_SET);
    uint8_t* buf = malloc(n);
    size_t done = 0;
    while (buf && done < (size_t)n) {
        ssize_t r = read(f, buf + done, n - done);
        if (r <= 0) break;
        done += r;
    }
    close(f);
    *size = done;
    return buf;
}

static double now(void) { return (double)sceKernelReadTsc() / sceKernelGetTscFrequency(); }

// ---- screen ------------------------------------------------------------------------------------------------------

static int video;
static OrbisKernelEqueue flip_queue;
static uint32_t* fb[2];
static int cur, frame = 1;

static int video_init(void) {
    video = sceVideoOutOpen(ORBIS_VIDEO_USER_MAIN, ORBIS_VIDEO_OUT_BUS_MAIN, 0, 0);
    if (video < 0) return -1;
    sceKernelCreateEqueue(&flip_queue, "garlic flip");
    sceVideoOutAddFlipEvent(flip_queue, video, 0);
    size_t size = (2ull * SCREEN_W * SCREEN_H * 4 + 0x1FFFFF) & ~0x1FFFFFull;
    off_t off;
    void* mem = NULL;
    if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size, 0x200000, 3, &off)) return -2;
    if (sceKernelMapDirectMemory(&mem, size, 0x33, 0, off, 0x200000)) return -3;
    fb[0] = mem;
    fb[1] = (uint32_t*)mem + SCREEN_W * SCREEN_H;
    OrbisVideoOutBufferAttribute attr;
    sceVideoOutSetBufferAttribute(&attr, 0x80000000, 1, 0, SCREEN_W, SCREEN_H, SCREEN_W);
    if (sceVideoOutRegisterBuffers(video, 0, (void**)fb, 2, &attr)) return -4;
    sceVideoOutSetFlipRate(video, 0);
    back = ui_screen_buf();   // drawn in cached memory, then copied to the write-combined frame buffer
    return back ? 0 : -5;
}

static void present(void) {
    static int stuck;
    static double tried;
    if (stuck && now() - tried < 5) return;   // (no screen: try again every 5 s, not at every frame)
    tried = now();
    memcpy(fb[cur], back, SCREEN_W * SCREEN_H * 4);
    sceVideoOutSubmitFlip(video, cur, ORBIS_VIDEO_OUT_FLIP_VSYNC, frame);
    // (at most half a second: after rest mode, or with the TV off, the flip may never come, and the server would stop)
    for (int i = 0;; i++) {
        OrbisVideoOutFlipStatus st;
        sceVideoOutGetFlipStatus(video, &st);
        if (st.flipArg >= frame) {
            if (stuck) say("screen: flips again");
            stuck = 0;
            break;
        }
        if (i == 5) {
            if (!stuck) say("screen: no flip for 0.5 s");
            stuck = 1;
            break;
        }
        OrbisKernelEvent ev;
        int count;
        OrbisKernelUseconds wait = 100000;
        sceKernelWaitEqueue(flip_queue, &ev, 1, &count, &wait);
    }
    cur ^= 1;
    frame++;
}

static void loading(void* user, float frac, const char* what) {
    static double last;
    double t = now();
    if (frac < 1.0f && t - last < 0.05) return;
    last = t;
    draw_loading(frac, user ? (const char*)user : what);
    present();
}

static void show_error(const char* what) {
    say("fatal: %s", what);
    for (;;) {
        draw_error(what);
        present();
    }
}

static void boot_report(void) {
    OrbisKernelSwVersion v;
    memset(&v, 0, sizeof(v));
    v.Size = sizeof(v);
    int r = sceKernelGetSystemSwVersion(&v);
    v.VersionString[sizeof(v.VersionString) - 1] = 0;
    const char* fw = v.VersionString;
    while (*fw == ' ' || *fw == '0') fw++;   // " 11.520.001" -> "11.520.001"
    size_t flex = 0;
    ((int32_t(*)(size_t*))sceKernelAvailableFlexibleMemorySize)(&flex);
    say("console: firmware %s (0x%08x%s); PS4 Pro hardware %d, Neo mode %d; direct memory %u MiB, system RAM free "
        "%u MiB; CPU TSC %.1f MHz, cpumode %d", r ? "?" : fw, (unsigned)v.Version, r ? ", query failed" : "",
        sceKernelHasNeoMode(), sceKernelIsNeoMode(), (unsigned)(sceKernelGetDirectMemorySize() >> 20),
        (unsigned)(flex >> 20), sceKernelGetTscFrequency() / 1e6, sceKernelGetCpumode());
}

// ---- the server --------------------------------------------------------------------------------------------------

static Engine eng;
static Tokenizer tok;
// The models next to it, in its GPU block: a chat model (LFM2, PMDL), an embedding model (embedding.txt) and a
// reranker (rerank.bin: its ids and the "yes" row minus the "no" row, pc/convert_gguf.py), one of each at most
static Engine eng2, eng_emb, eng_rr;
static Tokenizer tok2, tok_emb, tok_rr;
static struct { uint32_t hidden, im_start, im_end, think, think_end; float w[]; }* rr;
static const Tokenizer* cur_tok = &tok;   // the tokenizer of the model that answers (ServerConfig.tok)
static char main_id[64], second_id[64];   // what is loaded ("" = nothing yet)
static uint64_t main_snap;

static int encode_into(uint32_t* ids, int n, int max, const char* text) { return n + tok_encode(cur_tok, text, ids + n, max - n); }

static int shown = -1;   // what the server screen shows (-1: draw it again)

static int server_frame(void* user, const ServerStatus* st) {
    static char ip[16];
    const ServerConfig* cfg = user;
    // A frame only when what it shows changes (while answering, present would wait for the TV's refresh, up to 16 ms
    // per token); idle, the server checks for a connection 50 times a second and sleeps in between
    int now_shown = st->busy ? -2 - st->served : st->served;
    if (now_shown != shown || strcmp(ip, st->ip)) {
        shown = now_shown;
        memcpy(ip, st->ip, sizeof(ip));
        char models[400];   // what is loaded: the models and their contexts (four ids of up to 63 bytes fit)
        int n = snprintf(models, sizeof(models), "%s · %uK context", main_id, eng.ctx_limit / 1024);
        if (second_id[0])
            n += snprintf(models + n, sizeof(models) - n, " · %s · %uK context", second_id, eng2.ctx_limit / 1024);
        if (cfg->embed_model[0])
            n += snprintf(models + n, sizeof(models) - n, " · embeddings: %s", cfg->embed_model);
        if (cfg->rerank_model[0]) snprintf(models + n, sizeof(models) - n, " · rerank: %s", cfg->rerank_model);
        draw_server(st->ip, st->port, st->busy, st->busy ? st->served + 1 : st->served, models);
        present();
    } else if (!st->busy) {
        sceKernelUsleep(20000);
    }
    static uint64_t tick;   // as a video player: the console does not go to rest mode while the server runs
    uint64_t now = sceKernelGetProcessTime();
    if (now - tick > 10000000) tick = now, sceSystemServicePowerTick();
    return 0;   // the server runs until the app is closed
}

// The tokenizer into t: the model folder's tokenizer.bin, else the package's (every Qwen3.5 size has the same)
static int load_tokenizer(Tokenizer* t, uint8_t** data, const char* dir) {
    char p[160];
    size_t size;
    snprintf(p, sizeof(p), "%s/tokenizer.bin", dir);
    uint8_t* d = read_all(p, &size);
    if (!d) d = read_all(ASSETS "/tokenizer.bin", &size);
    Tokenizer n;
    if (!d || tok_load(&n, d, size)) {
        free(d);
        return -1;
    }
    tok_free(t);
    free(*data);
    *data = d, *t = n;
    return 0;
}

// MODELS_DIR/default.txt: a line per model, "id [context]". The first is the model the app starts with (context:
// at most that many positions); the second is loaded next to it, in its GPU block. Line k's id (0 = no such line).
static int default_line(int k, char* id, int size, uint32_t* ctx) {
    size_t n;
    char* d = (char*)read_all(MODELS_DIR "/default.txt", &n);
    char* p = d;
    for (int i = 0; p && p < d + n && i < k; i++) {
        char* nl = memchr(p, '\n', d + n - p);
        p = nl ? nl + 1 : d + n;
    }
    int len = 0;
    if (ctx) *ctx = 0;
    if (p && p < d + n) {
        while (p + len < d + n && p[len] != '\n' && p[len] != '\r' && p[len] != ' ' && len < size - 1) len++;
        memcpy(id, p, len);
        if (ctx && p + len < d + n && p[len] == ' ') *ctx = (uint32_t)strtoul(p + len + 1, NULL, 10);
    }
    id[len] = 0;
    free(d);
    return len;
}

// default.txt's lines 2 and 3, each into its engine in the main engine's block (before engine_ctx takes the rest)
static int embed_text(ServerConfig* cfg, const char* text, float* out, int* tokens);
static int rerank_pair(ServerConfig* cfg, const char* query, const char* doc, float* score, int* tokens);

static void load_one(ServerConfig* cfg, int line) {
    static uint8_t* tdata[3];
    char id[64], dir[160], p[192];
    if (!default_line(line, id, sizeof(id), NULL)) return;
    snprintf(dir, sizeof(dir), MODELS_DIR "/%s", id);
    snprintf(p, sizeof(p), "%s/embedding.txt", dir);
    int f = open(p, O_RDONLY), kind = f >= 0;   // 0 chat, 1 embedder, 2 reranker
    if (f >= 0) close(f);
    size_t rn;
    snprintf(p, sizeof(p), "%s/rerank.bin", dir);
    uint8_t* rd = read_all(p, &rn);
    if (rd) kind = 2;
    if (rd && (rn < 24 || memcmp(rd, "PRRK", 4) || rn != 24 + 4 * (size_t)((uint32_t*)rd)[1])) {
        say("model %s: rerank.bin is not a PRRK file", id);
        free(rd);
        return;
    }
    const char* used[3] = {second_id, cfg->embed_model, cfg->rerank_model};
    if (used[kind][0]) {
        say("model %s: there is one of its kind already (%s)", id, used[kind]);
        free(rd);
        return;
    }
    Engine* e = kind == 2 ? &eng_rr : kind ? &eng_emb : &eng2;
    Tokenizer* t = kind == 2 ? &tok_rr : kind ? &tok_emb : &tok2;
    uint64_t need = engine_need(dir), base = need ? engine_alloc(&eng, need) : 0;
    if (load_tokenizer(t, &tdata[kind], dir) || !base ||
        engine_init_at(e, base, need, dir, dir, loading, (void*)tr(S_LOADING_MODEL))) {
        say("model %s: %s", id, !need ? "not a PMDL / PML2 model" : !base ? "no memory" : e->error);
        free(rd);
        return;
    }
    if (kind == 2) {
        memmove(rd, rd + 4, rn - 4), rr = (void*)rd;
        snprintf(cfg->rerank_model, sizeof(cfg->rerank_model), "%s", id);
        cfg->rerank = rerank_pair;
    } else if (kind) {
        snprintf(cfg->embed_model, sizeof(cfg->embed_model), "%s", id);
        cfg->embed_dim = (int)e->hidden, cfg->embed = embed_text;
    } else {
        snprintf(second_id, sizeof(second_id), "%s", id);
    }
    static const char* name[3] = {"chat", "embedding", "rerank"};
    say("%s model %s: %u MiB, hidden %u, context %u", name[kind], id, (unsigned)(need >> 20), e->hidden, e->max_seq);
}

static void load_beside(ServerConfig* cfg) {
    second_id[0] = cfg->embed_model[0] = cfg->rerank_model[0] = 0;
    free(rr);
    rr = NULL;
#if defined(GARLIC_CLEF)
    return;   // (Garlic Clef: no second model; default.txt is Garlic LLM's)
#endif
    load_one(cfg, 1);
    load_one(cfg, 2);
}

static int embed_text(ServerConfig* cfg, const char* text, float* out, int* tokens) {
    (void)cfg;
    int max = (int)eng_emb.max_seq;
    uint32_t* ids = malloc(max * sizeof(uint32_t));
    if (!ids) return -1;
    int n = tok_encode(&tok_emb, text ? text : "", ids, max - 1);
    if (n < 0) n = 0;
    ids[n++] = eng_emb.eos2;   // (Qwen3-Embedding: the text, then <|endoftext|>, whose state is the embedding)
    uint32_t next;
    engine_reset(&eng_emb);
    int r = engine_run(&eng_emb, ids, n, 0, 0.0f, 0, &next);
    free(ids);
    if (r) return say("embedding: %s", eng_emb.error), -1;
    const volatile float* x = (const volatile float*)(uintptr_t)eng_emb.xn;   // the final norm at the last token
    double s = 0;
    for (uint32_t k = 0; k < eng_emb.hidden; k++) out[k] = x[k], s += (double)out[k] * out[k];
    float f = s > 0 ? (float)(1.0 / sqrt(s)) : 0.0f;
    for (uint32_t k = 0; k < eng_emb.hidden; k++) out[k] *= f;
    *tokens = n;
    return 0;
}

// Qwen3-Reranker on (query, doc): its prompt (the GGUF's tokenizer.chat_template.rerank, as llama.cpp fills it), then
// sigmoid((yes - no) . the final norm at the last token) = P("yes"). A document too long loses its end.
static int rerank_pair(ServerConfig* cfg, const char* query, const char* doc, float* score, int* tokens) {
    (void)cfg;
    static const char sys[] = "system\nJudge whether the Document meets the requirements based on the Query and the "
                              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".";
    static const char user[] = "user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the "
                               "query\n<Query>: %s\n<Document>: %s";
    int max = (int)eng_rr.max_seq, tail = 12;   // (tail: room for what follows the user turn)
    size_t len = sizeof(user) + strlen(query) + strlen(doc);
    uint32_t* ids = malloc(max * sizeof(uint32_t));
    char* u = malloc(len);
    if (!ids || !u) return free(ids), free(u), -1;
    snprintf(u, len, user, query, doc);
    int n = 0;
    ids[n++] = rr->im_start;
    n += tok_encode(&tok_rr, sys, ids + n, max - n);
    ids[n++] = rr->im_end;
    n += tok_encode(&tok_rr, "\n", ids + n, max - n);
    ids[n++] = rr->im_start;
    n += tok_encode(&tok_rr, u, ids + n, max - tail - n);
    free(u);
    ids[n++] = rr->im_end;
    n += tok_encode(&tok_rr, "\n", ids + n, max - n);
    ids[n++] = rr->im_start;
    n += tok_encode(&tok_rr, "assistant\n", ids + n, max - n);
    ids[n++] = rr->think;
    n += tok_encode(&tok_rr, "\n\n", ids + n, max - n);
    ids[n++] = rr->think_end;
    n += tok_encode(&tok_rr, "\n\n", ids + n, max - n);
    uint32_t next;
    engine_reset(&eng_rr);
    int r = engine_run(&eng_rr, ids, n, 0, 0.0f, 0, &next);
    free(ids);
    if (r) return say("rerank: %s", eng_rr.error), -1;
    const volatile float* x = (const volatile float*)(uintptr_t)eng_rr.xn;   // the final norm at the last token
    double s = 0;
    for (uint32_t k = 0; k < rr->hidden; k++) s += (double)rr->w[k] * x[k];
    *score = (float)(1.0 / (1.0 + exp(-s)));
    *tokens = n;
    return 0;
}

// The model that answers: the main one or the one beside it (both stay loaded)
static void use(ServerConfig* cfg, int second) {
    Engine* e = second ? &eng2 : &eng;
    cfg->eng = e, cfg->tok = cur_tok = second ? &tok2 : &tok;
    cfg->im_start = e->im_start, cfg->im_end = e->im_end;
    cfg->snap = second || !e->qwen35 ? 0 : main_snap;   // (engine_state_copy: Qwen3.5 only)
    cfg->think = e->think ? e->think : e->qwen35 ? THINK : 0;   // (Qwen3 PMDL: no think block)
    cfg->think_end = e->think ? e->think_end : e->qwen35 ? THINK_END : 0;
    cfg->bos = e->bos, cfg->think_last = e->lfm;
    snprintf(cfg->model, sizeof(cfg->model), "%s", second ? second_id : main_id);
}

// Model `id` (MODEL_ID: the package's idx files; else the folder MODELS_DIR/id) with its context and MTP head, into
// the engine's GPU memory, and default.txt's second model next to it; the main one loaded is the next start's
// (default.txt's first line). A model already loaded only answers from now on.
static int load_model(ServerConfig* cfg, const char* id) {
    static uint8_t* tdata;
    if (main_id[0] && !strcmp(id, main_id)) return use(cfg, 0), say("model: %s (loaded)", id), 0;
    if (second_id[0] && !strcmp(id, second_id)) return use(cfg, 1), say("model: %s (loaded)", id), 0;
    char dir[160];
#if defined(GARLIC_CLEF)
    snprintf(dir, sizeof(dir), MODELS_DIR "/%s", id);   // (no built-in model)
#else
    if (strcmp(id, MODEL_ID)) snprintf(dir, sizeof(dir), MODELS_DIR "/%s", id);
    else snprintf(dir, sizeof(dir), "%s", ASSETS);
#endif
    say("model: %s (%s)", id, dir);
    shown = -1;
    main_id[0] = second_id[0] = 0;   // (the second model is in the main one's block: loaded again after it)
    use(cfg, 0);
    if (load_tokenizer(&tok, &tdata, dir)) return snprintf(eng.error, sizeof(eng.error), "no tokenizer for %s", id), -1;
    say("tokenizer: %u tokens", tok.n_vocab);
    int r = eng.mem ? engine_load(&eng, ASSETS, dir, loading, (void*)tr(S_LOADING_MODEL))
                    : engine_init(&eng, ASSETS, dir, loading, (void*)tr(S_LOADING_MODEL));
    if (r) return -1;
    uint64_t per_block = 0, reserve = 0;
#ifdef GARLIC_SPEC
    int spec = !spec_init(&eng, dir);
    if (spec) reserve = spec_need(&eng, &per_block);
#endif
    load_beside(cfg);
    // the state snapshot of the server (+ the MTP head's carry, which engine_state_size counts once the head is in)
    main_snap = engine_alloc(&eng, engine_state_size(&eng) + eng.hidden * 4);
    char first[64];
#if defined(GARLIC_CLEF)
    eng.ctx_cap = 16384;   // (a decision prompt: encode_record's max_length)
    server_clef_init(cfg, id);
#else
    uint32_t cap;
    if (default_line(0, first, sizeof(first), &cap) && !strcmp(first, id)) eng.ctx_cap = cap;
#endif
    if (engine_ctx(&eng, per_block, reserve)) return -1;
    say("language model ready; GPU memory used %u of %u MiB; context cache %s, %u tokens",
        (unsigned)(eng.next >> 20), (unsigned)(eng.mem_size >> 20), eng.tq ? "TurboQuant 4-bit" : "fp16",
        eng.ctx_limit);
#ifdef GARLIC_SPEC
    if (!spec || spec_start(&eng)) say("spec: no MTP head (mtp.idx, the q4s model or memory missing)");
#endif
    say("GPU memory used: %u of %u MiB", (unsigned)(eng.next >> 20), (unsigned)(eng.mem_size >> 20));
    snprintf(main_id, sizeof(main_id), "%s", id);
    use(cfg, 0);
    if (strcmp(first, id)) {   // default.txt: this model first, the rest of the lines as they were
        size_t n;
        char* d = (char*)read_all(MODELS_DIR "/default.txt", &n);
        char* rest = d ? memchr(d, '\n', n) : NULL;
        mkdir(MODELS_DIR, 0777);
        int f = open(MODELS_DIR "/default.txt", O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (f >= 0) {
            write(f, id, strlen(id)), write(f, "\n", 1);
            if (rest) write(f, rest + 1, d + n - rest - 1);
            close(f);
        }
        free(d);
    }
    return 0;
}

// A switch that failed: back to the model before it (or to the built-in one)
static int load_or_back(ServerConfig* cfg, const char* id) {
    char before[64];
    snprintf(before, sizeof(before), "%s", cfg->model);
    if (!load_model(cfg, id)) return 0;
    char why[160];
    snprintf(why, sizeof(why), "%s", eng.error);
    say("model %s: %s", id, why);
    if (load_model(cfg, before) && load_model(cfg, MODEL_ID)) show_error(eng.error);
    snprintf(eng.error, sizeof(eng.error), "%s", why);
    return -1;
}

int main(void) {
    if (rename(LOG_FILE, LOG_PREV)) unlink(LOG_FILE);   // the last log of this app is kept, as LOG_PREV
    say("starting");
    boot_report();
    int lang = 1;
    sceSystemServiceParamGetInt(ORBIS_SYSTEM_SERVICE_PARAM_ID_LANG, &lang);
    ui_lang = lang_from_system(lang);
    int vr = video_init();
    if (vr) {
        say("video init failed: %d", vr);
        for (;;) sceKernelUsleep(1000000);
    }
    if (ui_init(ASSETS)) {
        say("ui assets missing: %s", ui_error);
        for (;;) sceKernelUsleep(1000000);
    }
    sceSystemServiceHideSplashScreen();   // the system shows pic1.png until the app says it is drawing
    loading((void*)tr(S_PREPARING), 0.0f, NULL);
    eng_margin_mb = 64 - ui_screen_pool_mb();   // (the screen block came out of the system's 64 MiB)
    ServerConfig cfg = {.eng = &eng, .tok = &tok, .think = THINK, .think_end = THINK_END, .max_reply = MAX_REPLY,
                        .encode = encode_into, .frame = server_frame, .load = load_or_back};
    cfg.user = &cfg;
    char id[64];
#if defined(GARLIC_CLEF)
    snprintf(id, sizeof(id), "%s", MODEL_ID);
#else
    if (!default_line(0, id, sizeof(id), NULL)) snprintf(id, sizeof(id), "%s", MODEL_ID);   // the model of the last run
#endif
    if (load_model(&cfg, id)) {
        say("model %s: %s", id, eng.error);
        if (!strcmp(id, MODEL_ID) || load_model(&cfg, MODEL_ID)) show_error(eng.error);
    }
    if (server_run(&cfg)) show_error(eng.error);
    for (;;) sceKernelUsleep(1000000);
}
