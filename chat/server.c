// The OpenAI-compatible API server (see server.h): sockets, request assembly, routing and the JSON replies.
// One connection at a time; it is read without blocking, a little per loop turn, so the screen stays live.

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <math.h>
#ifdef __SSE4_1__
#include <smmintrin.h>
#endif
#include <fcntl.h>
#include <unistd.h>
#include <orbis/Net.h>
#include <orbis/NetCtl.h>
#include <orbis/libkernel.h>

#include "clef.h"
#include "server.h"
#include "ui.h"

#define CREATED 1763000000      // "created" in every reply: fixed for the run
#define HEAD_MAX 16384          // request line + headers
#define IDLE_S 30.0             // a client silent this long is dropped (the next one is waiting)

// ---- the sceNet layer: the only place that knows the console's socket calls ------------------------------------
// The constants are FreeBSD's (the console's network stack); sceNet errors are 0x80410100 | errno.
#define NET_SOL_SOCKET 0xffff
#define NET_SO_REUSEADDR 0x0004
#define NET_SO_NOSIGPIPE 0x0800
#define NET_SO_NBIO 0x1200
#define NET_EAGAIN ((int32_t)0x80410123)

typedef struct {
    uint8_t len, family;
    uint16_t port;
    uint32_t addr;
    char zero[8];
} SockIn;

static double now_s(void) { return (double)sceKernelReadTsc() / sceKernelGetTscFrequency(); }

static void net_nbio(int fd) {
    int on = 1;
    sceNetSetsockopt(fd, NET_SOL_SOCKET, NET_SO_NBIO, &on, sizeof(on));
    sceNetSetsockopt(fd, NET_SOL_SOCKET, NET_SO_NOSIGPIPE, &on, sizeof(on));
}

static int net_listen(int port, char* err, size_t errn) {
    sceNetInit();
    int fd = sceNetSocket("garlic api", ORBIS_NET_AF_INET, ORBIS_NET_SOCK_STREAM, 0);
    if (fd < 0) {
        snprintf(err, errn, "server: socket failed (0x%08X)", (unsigned)fd);
        return -1;
    }
    int on = 1;
    sceNetSetsockopt(fd, NET_SOL_SOCKET, NET_SO_REUSEADDR, &on, sizeof(on));
    SockIn a = {sizeof(SockIn), ORBIS_NET_AF_INET, sceNetHtons((uint16_t)port), 0, {0}};
    int r = sceNetBind(fd, (const OrbisNetSockaddr*)&a, sizeof(a));
    if (r >= 0) r = sceNetListen(fd, 8);
    if (r < 0) {
        snprintf(err, errn, "server: port %d not available (0x%08X)", port, (unsigned)r);
        sceNetSocketClose(fd);
        return -1;
    }
    net_nbio(fd);
    return fd;
}

static void net_ip(char* ip) {
    static int ctl;
    OrbisNetCtlInfo info;
    if (!ctl) ctl = sceNetCtlInit() >= 0 ? 1 : -1;
    memset(&info, 0, sizeof(info));
    if (sceNetCtlGetInfo(ORBIS_NET_CTL_INFO_IP_ADDRESS, &info) >= 0) {
        memcpy(ip, info.ip_address, 15);
        ip[15] = 0;
    }
}

// Sends everything; a full socket buffer is waited out (up to IDLE_S). 0 = sent, -1 = the client is gone.
static int net_send(int fd, const char* p, size_t n) {
    double t0 = now_s();
    while (n) {
        int r = sceNetSend(fd, p, n, 0);
        if (r > 0) {
            p += r, n -= r, t0 = now_s();
            continue;
        }
        if (r != NET_EAGAIN || now_s() - t0 > IDLE_S) return -1;
        sceKernelUsleep(1000);
    }
    return 0;
}

// ---- a growing text buffer and the JSON writer -----------------------------------------------------------------

typedef struct {
    char* p;
    size_t n, cap;
} Buf;

static void buf_put(Buf* b, const char* s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 1024;
        while (cap < b->n + n + 1) cap *= 2;
        char* p = realloc(b->p, cap);
        if (!p) return;
        b->p = p, b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

static void buf_puts(Buf* b, const char* s) { buf_put(b, s, strlen(s)); }

static void buf_printf(Buf* b, const char* fmt, ...) {
    char t[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(t, sizeof(t), fmt, ap);
    va_end(ap);
    if (n > 0) buf_put(b, t, n < (int)sizeof(t) ? (size_t)n : sizeof(t) - 1);
}

// s as a JSON string, quotes included; bytes >= 0x80 pass through (UTF-8 is valid JSON)
static void json_str(Buf* b, const char* s, size_t n) {
    buf_put(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            char e[2] = {'\\', (char)c};
            buf_put(b, e, 2);
        } else if (c == '\n') buf_put(b, "\\n", 2);
        else if (c == '\r') buf_put(b, "\\r", 2);
        else if (c == '\t') buf_put(b, "\\t", 2);
        else if (c < 0x20) buf_printf(b, "\\u%04x", c);
        else buf_put(b, (const char*)&c, 1);
    }
    buf_put(b, "\"", 1);
}

// ---- replies ---------------------------------------------------------------------------------------------------

static const char* status_text(int code) {
    switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    default: return "Internal Server Error";
    }
}

static void reply(int fd, int code, const char* type, const char* body, size_t n) {
    char head[256];
    int h = snprintf(head, sizeof(head),
                     "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %u\r\nConnection: close\r\n\r\n", code,
                     status_text(code), type, (unsigned)n);
    if (net_send(fd, head, h) == 0) net_send(fd, body, n);
}

static void reply_json(int fd, int code, const Buf* b) { reply(fd, code, "application/json", b->p ? b->p : "", b->n); }

static void reply_error(int fd, int code, const char* type, const char* message) {
    Buf b = {0};
    buf_puts(&b, "{\"error\":{\"message\":");
    json_str(&b, message, strlen(message));
    buf_puts(&b, ",\"type\":");
    json_str(&b, type, strlen(type));
    buf_puts(&b, "}}");
    reply_json(fd, code, &b);
    free(b.p);
    say("server: %d %s", code, message);
}

// A model the server can load: MODEL_ID, or a folder of MODELS_DIR with a model.idx (a plain name: no '/', no '.')
// The built-in model is there when the weights file its idx names is (moved away: neither listed nor loaded)
static int builtin_exists(void) {
    char path[129] = "";
    int f = open("/app0/assets/model.idx", O_RDONLY);
    if (f >= 0) pread(f, path, 128, 52), close(f);
    path[128] = 0;
    const char* base = strrchr(path, '/');
    char in_pkg[160];   // (a full build has it in the package, as engine.c weights_locate)
    snprintf(in_pkg, sizeof(in_pkg), "/app0/models/%s", base ? base + 1 : path);
    int w = open(path, O_RDONLY);
    if (w < 0) w = open(in_pkg, O_RDONLY);
    if (w >= 0) close(w);
    return w >= 0;
}

static int model_exists(const char* id) {
#if !defined(GARLIC_CLEF)   // (Garlic Clef: MODEL_ID is a folder too)
    if (!strcmp(id, MODEL_ID)) return builtin_exists();
#endif
    if (!*id || strlen(id) > 48 || strchr(id, '/') || id[0] == '.') return 0;
    char p[128];
    snprintf(p, sizeof(p), MODELS_DIR "/%s/model.idx", id);
    int f = open(p, O_RDONLY);
    if (f >= 0) close(f);
    return f >= 0;
}

static void model_entry(Buf* b, const char* id, int* first) {
    buf_printf(b, "%s{\"id\":", *first ? "" : ",");
    json_str(b, id, strlen(id));
    buf_printf(b, ",\"object\":\"model\",\"created\":%d,\"owned_by\":\"garlic\"}", CREATED);
    *first = 0;
}

// The loaded model first, then the others (the built-in one and the folders)
static void models(ServerConfig* cfg, int fd) {
    Buf b = {0};
    int first = 1;
    buf_puts(&b, "{\"object\":\"list\",\"data\":[");
    model_entry(&b, cfg->model, &first);
    if (strcmp(cfg->model, MODEL_ID) && builtin_exists()) model_entry(&b, MODEL_ID, &first);
    if (cfg->embed_model[0]) model_entry(&b, cfg->embed_model, &first);
    if (cfg->rerank_model[0]) model_entry(&b, cfg->rerank_model, &first);
    DIR* d = opendir(MODELS_DIR);
    for (struct dirent* x; d && (x = readdir(d));)
        if (strcmp(x->d_name, cfg->model) && strcmp(x->d_name, MODEL_ID) && strcmp(x->d_name, cfg->embed_model) &&
            strcmp(x->d_name, cfg->rerank_model) && model_exists(x->d_name))
            model_entry(&b, x->d_name, &first);
    if (d) closedir(d);
    buf_puts(&b, "]}");
    reply_json(fd, 200, &b);
    free(b.p);
}

// ---- the JSON parser: reads the request in place, keeping only the fields the server uses -----------------------

typedef struct {
    const char* p;
    const char* end;
    int depth;
} Json;

static void j_ws(Json* j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++;
}

static int j_peek(Json* j) {
    j_ws(j);
    return j->p < j->end ? (unsigned char)*j->p : -1;
}

static int j_eat(Json* j, char c) {
    if (j_peek(j) != c) return 0;
    j->p++;
    return 1;
}

static void put_utf8(Buf* b, uint32_t c) {
    char u[4];
    int n;
    if (c < 0x80) u[0] = (char)c, n = 1;
    else if (c < 0x800) u[0] = (char)(0xC0 | c >> 6), u[1] = (char)(0x80 | (c & 63)), n = 2;
    else if (c < 0x10000)
        u[0] = (char)(0xE0 | c >> 12), u[1] = (char)(0x80 | (c >> 6 & 63)), u[2] = (char)(0x80 | (c & 63)), n = 3;
    else
        u[0] = (char)(0xF0 | c >> 18), u[1] = (char)(0x80 | (c >> 12 & 63)), u[2] = (char)(0x80 | (c >> 6 & 63)),
        u[3] = (char)(0x80 | (c & 63)), n = 4;
    if (b) buf_put(b, u, n);
}

static int j_hex4(Json* j, uint32_t* v) {
    if (j->end - j->p < 4) return 0;
    *v = 0;
    for (int i = 0; i < 4; i++) {
        char c = *j->p++;
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return 0;
        *v = *v << 4 | d;
    }
    return 1;
}

// A string, decoded into out (NULL = skipped). 1 = ok.
static int j_str(Json* j, Buf* out) {
    if (!j_eat(j, '"')) return 0;
    while (j->p < j->end) {
        const char* run = j->p;
        while (j->p < j->end && *j->p != '"' && *j->p != '\\' && (unsigned char)*j->p >= 0x20) j->p++;
        if (out && j->p > run) buf_put(out, run, j->p - run);
        if (j->p >= j->end || (unsigned char)*j->p < 0x20) return 0;
        char c = *j->p++;
        if (c == '"') return 1;
        if (j->p >= j->end) return 0;
        c = *j->p++;
        uint32_t u;
        switch (c) {
        case '"': case '\\': case '/': if (out) buf_put(out, &c, 1); break;
        case 'b': put_utf8(out, 8); break;
        case 'f': put_utf8(out, 12); break;
        case 'n': put_utf8(out, 10); break;
        case 'r': put_utf8(out, 13); break;
        case 't': put_utf8(out, 9); break;
        case 'u':
            if (!j_hex4(j, &u)) return 0;
            if (u >= 0xD800 && u < 0xDC00) {   // a surrogate pair, else U+FFFD
                uint32_t lo;
                if (j->end - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') {
                    const char* back = j->p;
                    j->p += 2;
                    if (j_hex4(j, &lo) && lo >= 0xDC00 && lo < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                    else j->p = back, u = 0xFFFD;
                } else
                    u = 0xFFFD;
            } else if (u >= 0xDC00 && u < 0xE000)
                u = 0xFFFD;
            put_utf8(out, u);
            break;
        default: return 0;
        }
    }
    return 0;
}

static int j_num(Json* j, double* v) {
    j_ws(j);
    const char* s0 = j->p;
    while (j->p < j->end && strchr("+-0123456789.eE", *j->p)) j->p++;
    size_t n = j->p - s0;
    if (!n || n > 63) return 0;
    char t[64];
    memcpy(t, s0, n);
    t[n] = 0;
    char* e;
    *v = strtod(t, &e);
    return *e == 0;
}

static int j_lit(Json* j, const char* w) {
    size_t n = strlen(w);
    j_ws(j);
    if ((size_t)(j->end - j->p) < n || memcmp(j->p, w, n)) return 0;
    j->p += n;
    return 1;
}

static int j_skip(Json* j) {
    int c = j_peek(j);
    if (c == '"') return j_str(j, NULL);
    if (c == '{' || c == '[') {
        if (++j->depth > 64) return 0;
        j->p++;
        char close = c == '{' ? '}' : ']';
        if (!j_eat(j, close)) {
            do {
                if (c == '{' && (!j_str(j, NULL) || !j_eat(j, ':'))) return 0;
                if (!j_skip(j)) return 0;
            } while (j_eat(j, ','));
            if (!j_eat(j, close)) return 0;
        }
        j->depth--;
        return 1;
    }
    if (c == 't') return j_lit(j, "true");
    if (c == 'f') return j_lit(j, "false");
    if (c == 'n') return j_lit(j, "null");
    double v;
    return j_num(j, &v);
}

// Walks an object: for every key calls field(j, key, user), which reads the value (0 = bad). 1 = ok.
static int j_object(Json* j, int (*field)(Json*, const char*, void*), void* user) {
    if (!j_eat(j, '{')) return 0;
    if (j_eat(j, '}')) return 1;
    do {
        Buf key = {0};
        int ok = j_str(j, &key) && j_eat(j, ':') && field(j, key.p ? key.p : "", user);
        free(key.p);
        if (!ok) return 0;
    } while (j_eat(j, ','));
    return j_eat(j, '}');
}

// ---- the request ---------------------------------------------------------------------------------------------------

enum { ROLE_SYSTEM, ROLE_USER, ROLE_ASSISTANT };
static const char* const role_names[] = {"system", "user", "assistant"};

typedef struct {
    int role;
    Buf text;
} Message;

typedef struct {
    Message* msg;
    int n, cap;
    double temperature;
    long max_tokens, max_completion;   // -1 = absent
    int stream, seed, has_seed;
    Buf model;                         // "model", empty = the loaded one
} Request;

typedef struct {
    Buf type, text;
} Part;

static int part_field(Json* j, const char* key, void* user) {
    Part* p = user;
    if (!strcmp(key, "type")) return j_peek(j) == '"' ? j_str(j, &p->type) : j_skip(j);
    if (!strcmp(key, "text")) return j_peek(j) == '"' ? j_str(j, &p->text) : j_skip(j);
    return j_skip(j);
}

static int content(Json* j, Buf* out) {
    int c = j_peek(j);
    if (c == '"') return j_str(j, out);
    if (c != '[') return j_skip(j);   // null or anything else: no text
    j->p++;
    if (j_eat(j, ']')) return 1;
    do {
        Part p = {{0}, {0}};
        int ok = j_peek(j) == '{' ? j_object(j, part_field, &p) : j_skip(j);
        if (ok && p.type.p && !strcmp(p.type.p, "text") && p.text.n) buf_put(out, p.text.p, p.text.n);
        free(p.type.p), free(p.text.p);
        if (!ok) return 0;
    } while (j_eat(j, ','));
    return j_eat(j, ']');
}

static int message_field(Json* j, const char* key, void* user) {
    Message* m = user;
    if (!strcmp(key, "content")) return content(j, &m->text);
    if (!strcmp(key, "role")) {
        Buf r = {0};
        if (j_peek(j) != '"') return j_skip(j);
        int ok = j_str(j, &r);
        const char* s = r.p ? r.p : "";
        m->role = !strcmp(s, "system") || !strcmp(s, "developer") ? ROLE_SYSTEM : !strcmp(s, "assistant") ? ROLE_ASSISTANT : ROLE_USER;
        free(r.p);
        return ok;
    }
    return j_skip(j);
}

static int messages(Json* j, Request* r) {
    if (!j_eat(j, '[')) return 0;
    if (j_eat(j, ']')) return 1;
    do {
        if (r->n == r->cap) {
            int cap = r->cap ? r->cap * 2 : 16;
            Message* m = realloc(r->msg, cap * sizeof(Message));
            if (!m) return 0;
            r->msg = m, r->cap = cap;
        }
        Message* m = &r->msg[r->n++];
        memset(m, 0, sizeof(*m));
        m->role = ROLE_USER;
        if (!j_object(j, message_field, m)) return 0;
    } while (j_eat(j, ','));
    return j_eat(j, ']');
}

static int request_field(Json* j, const char* key, void* user) {
    Request* r = user;
    double v;
    if (j_peek(j) == 'n') return j_lit(j, "null");   // null = absent
    if (!strcmp(key, "messages")) return messages(j, r);
    if (!strcmp(key, "model")) return j_peek(j) == '"' ? j_str(j, &r->model) : j_skip(j);
    if (!strcmp(key, "stream")) {
        if (j_lit(j, "true")) r->stream = 1;
        else if (j_lit(j, "false")) r->stream = 0;
        else return 0;
        return 1;
    }
    if (!strcmp(key, "temperature") || !strcmp(key, "max_tokens") || !strcmp(key, "max_completion_tokens") ||
        !strcmp(key, "seed")) {
        if (!j_num(j, &v)) return 0;
        if (key[0] == 't') r->temperature = v;
        else if (key[0] == 's') r->seed = (int)(long long)v, r->has_seed = 1;
        else if (!strcmp(key, "max_tokens")) r->max_tokens = v < 0 ? 0 : v > 1e9 ? 1000000000L : (long)v;
        else r->max_completion = v < 0 ? 0 : v > 1e9 ? 1000000000L : (long)v;
        return 1;
    }
    return j_skip(j);
}

static void request_free(Request* r) {
    for (int i = 0; i < r->n; i++) free(r->msg[i].text.p);
    free(r->msg);
    free(r->model.p);
}

// ---- chat completions ------------------------------------------------------------------------------------------

static int leaving;   // frame asked to leave while a request ran: the reply ends, then server mode
// The ids in the model's cache: the last prompt and every generated id that was fed (not the final stop token,
// sampled but never fed). A prompt that starts with exactly these is fed from where they end (server_run owns it).
static uint32_t* cache;
static int cached;
static int snap_n;    // the model's state at position snap_n (before the last prompt's last token) is in cfg->snap;
                      // 0 = none

// The prompt as the chat renders it: every message, then a new assistant turn; returns its length.
static int render(ServerConfig* cfg, const Request* r, uint32_t* ids, int max) {
    int n = 0;
    if (cfg->bos) ids[n++] = cfg->bos;
    for (int i = 0; i <= r->n && n < max - 16; i++) {
        int role = i < r->n ? r->msg[i].role : ROLE_ASSISTANT;
        ids[n++] = cfg->im_start;
        n = cfg->encode(ids, n, max - 16, role_names[role]);
        n = cfg->encode(ids, n, max - 16, "\n");
        if (role == ROLE_ASSISTANT && cfg->think && !(cfg->think_last && i < r->n)) {   // empty think block
            ids[n++] = cfg->think;
            if (!cfg->think_last) n = cfg->encode(ids, n, max - 16, "\n\n");
            ids[n++] = cfg->think_end;   // (LFM2.5 thinks anyway without the "\n" after it)
            n = cfg->encode(ids, n, max - 16, cfg->think_last ? "\n" : "\n\n");
        }
        if (i == r->n) break;
        if (r->msg[i].text.p) n = cfg->encode(ids, n, max - 16, r->msg[i].text.p);
        ids[n++] = cfg->im_end;
        n = cfg->encode(ids, n, max - 16, "\n");
    }
    return n;
}

typedef struct {
    Buf text;           // plain: the reply so far
    int completion;     // tokens sent as text
    int fd, stream, id;
    uint8_t pend[8];    // stream: the bytes of a UTF-8 character not complete yet
    int npend;
    int gone;           // stream: the client closed the connection
    const char* model;
} Out;

// One chunk of the stream: delta is the JSON of the delta object, finish NULL = null; usage only with a finish.
static void chunk(Out* o, const char* delta, size_t dn, const char* finish, int prompt) {
    Buf b = {0};
    buf_printf(&b, "data: {\"id\":\"chatcmpl-%d\",\"object\":\"chat.completion.chunk\",\"created\":%d,"
                   "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":", o->id, CREATED, o->model);
    buf_put(&b, delta, dn);
    if (finish)
        buf_printf(&b, ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                       "\"total_tokens\":%d}}\n\n", finish, prompt, o->completion, prompt + o->completion);
    else
        buf_puts(&b, ",\"finish_reason\":null}]}\n\n");
    if (!o->gone && b.p && net_send(o->fd, b.p, b.n)) o->gone = 1;
    free(b.p);
}

static void emit(ServerConfig* cfg, Out* o, uint32_t token) {
    const uint8_t* bytes;
    int nb = tok_piece(cfg->tok, token, &bytes);
    o->completion++;
    if (!o->stream) {
        if (nb > 0) buf_put(&o->text, (const char*)bytes, nb);
        return;
    }
    Buf text = {0};   // only complete UTF-8 characters go out
    for (int i = 0; i < nb; i++) {
        o->pend[o->npend++] = bytes[i];
        uint8_t c0 = o->pend[0];
        int need = c0 < 0x80 ? 1 : (c0 >> 5) == 6 ? 2 : (c0 >> 4) == 14 ? 3 : (c0 >> 3) == 30 ? 4 : 1;
        if (o->npend >= need || o->npend == 8) {
            buf_put(&text, (const char*)o->pend, o->npend);
            o->npend = 0;
        }
    }
    if (text.n) {
        Buf d = {0};
        buf_puts(&d, "{\"content\":");
        json_str(&d, text.p, text.n);
        buf_puts(&d, "}");
        chunk(o, d.p, d.n, NULL, 0);
        free(d.p);
    }
    free(text.p);
}

static void cache_add(uint32_t t, int pos) {
    if (cached == pos) cache[cached++] = t;
}

// The prompt (only its new tail when the cache holds the rest), then the reply one token per call, several per call
// with the MTP head. 0 = done (*finish set), -1 = engine error (eng->error).
static int generate(ServerConfig* cfg, ServerStatus* st, const uint32_t* ids, int n, int max_new, float temperature,
                    uint32_t seed, Out* o, const char** finish) {
    Engine* e = cfg->eng;
    uint32_t next;
    // The whole cache, or the last prompt (its state saved before its last token) when the new one goes another way
    // after it (a client that sends the reply back in other tokens, or changes it) or is the same again
    int same = 0;
    while (same < cached && same < n && ids[same] == cache[same]) same++;
    int from = same == cached && cached < n ? cached : 0;
    if (!from && snap_n && snap_n <= same && snap_n < n && !engine_state_copy(e, cfg->snap, 0)) from = snap_n;
    if (!from) engine_reset(e);
    say("server: prompt %d tokens, the first %d as before: feeding %d", n, same, n - from);
    cached = snap_n = 0;   // (valid again once the prompt is in)
    double t0 = now_s();
    if (cfg->snap) {   // all but the last token, the state saved, then the last one (drawing after it needs it fed)
        if (from < n - 1 && engine_run(e, ids + from, n - 1 - from, from, temperature, seed, &next)) return -1;
        from = n - 1;
        if (!engine_state_copy(e, cfg->snap, 1)) snap_n = from;
    }
    if (engine_run(e, ids + from, n - from, from, temperature, seed++, &next)) return -1;
    say("server: prompt in %.2f s", now_s() - t0);
    memcpy(cache, ids, n * sizeof(uint32_t));
    cached = n;
    int pos = n;
    for (;;) {
        if (next == cfg->im_end || next == e->eos2) {
            *finish = "stop";
            return 0;
        }
        if (o->completion >= max_new || pos >= (int)e->ctx_limit - 1 || leaving || o->gone) {
            *finish = "length";
            return 0;
        }
        emit(cfg, o, next);
        if (cfg->frame(cfg->user, st)) leaving = 1;
        uint32_t t = next;
#ifdef GARLIC_SPEC
        if (spec_active(e)) {   // the MTP head drafts, the model keeps what it would have drawn itself
            uint32_t ex[8];
            int ne = 0;
            if (engine_spec_step(e, t, pos, temperature, seed++, max_new - o->completion + 1, ex, &ne, &next))
                return -1;
            cache_add(t, pos++);
            for (int i = 0; i < ne; i++) {
                if (ex[i] == cfg->im_end || ex[i] == e->eos2) {   // fed already: the cache no longer matches
                    cached = 0;
                    *finish = "stop";
                    return 0;
                }
                emit(cfg, o, ex[i]);
                cache_add(ex[i], pos++);
            }
            continue;
        }
#endif
        if (engine_run(e, &t, 1, pos, temperature, seed++, &next)) return -1;
        cache_add(t, pos++);
    }
}

// /data/garlic_tune.txt, read before every request (tests without restarting the app): "<K> <theta> <wait_us>",
// the MTP draft cap and threshold and how the CPU waits for the GPU (engine.h wait_us)
static void tune(Engine* e) {
    static char last[64];
    char b[64] = {0};
    int f = open("/data/garlic_prof.txt", O_RDONLY);
    e->prof_on = f >= 0;
    if (f >= 0) close(f);
    f = open("/data/garlic_tune.txt", O_RDONLY);
    if (f < 0) return;
    ssize_t n = read(f, b, sizeof(b) - 1);
    close(f);
    if (n <= 0 || !strcmp(b, last)) return;
    memcpy(last, b, sizeof(last));
    int k = -1, w = -1;
    float th = -1.0f;
    sscanf(b, "%d %f %d", &k, &th, &w);
#ifdef GARLIC_SPEC
    if (k >= 0) spec_kmax(k);
    if (th >= 0.0f) spec_theta(th);
#endif
    if (w >= 0) e->wait_us = w;
    say("server: tune K %d theta %.2f wait %d us", k, (double)th, e->wait_us);
}

// The model a request names (NULL or "" = the loaded one): loaded first (~40 s for the 9B), unless loaded.
// 0 = it answers; -1 = it does not (the error is sent)
static int switch_model(ServerConfig* cfg, int fd, const char* want) {
    if (!want || !*want || !strcmp(want, cfg->model)) return 0;
    if (!model_exists(want)) {
        reply_error(fd, 404, "model_not_found", "no such model on the console (GET /v1/models lists them)");
        return -1;
    }
    say("server: %s instead of %s", want, cfg->model);
    cached = snap_n = 0;
    int failed = cfg->load(cfg, want);   // (failed: the model before it answers again, or the built-in one)
    uint32_t* nc = realloc(cache, (cfg->eng->ctx_limit + 32) * sizeof(uint32_t));
    if (nc) cache = nc;
    if (failed || !nc) {
        reply_error(fd, 500, "server_error", cfg->eng->error[0] ? cfg->eng->error : "the model did not load");
        return -1;
    }
    say("server: %s answers, context %u", cfg->model, cfg->eng->ctx_limit);
    return 0;
}

static void completions(ServerConfig* cfg, ServerStatus* st, int fd, const char* body, size_t len) {
    Engine* e = cfg->eng;
    tune(e);
    Request r = {NULL, 0, 0, 0.7, -1, -1, 0, 0, 0};
    Json j = {body, body + len, 0};
    if (!j_object(&j, request_field, &r) || j_peek(&j) != -1) {
        reply_error(fd, 400, "invalid_request_error", "the body is not valid JSON");
        request_free(&r);
        return;
    }
    if (!r.n) {
        reply_error(fd, 400, "invalid_request_error", "messages is missing or empty");
        request_free(&r);
        return;
    }
    if (switch_model(cfg, fd, r.model.p)) {
        request_free(&r);
        return;
    }
    e = cfg->eng;
    int max = (int)e->ctx_limit + 32;   // (the cache has the same size)
    uint32_t* ids = malloc(max * sizeof(uint32_t));
    int n = ids ? render(cfg, &r, ids, max) : max;
    if (n >= (int)e->ctx_limit - 1) {
        reply_error(fd, 400, "invalid_request_error", "the prompt does not fit the context");
        free(ids);
        request_free(&r);
        return;
    }
    float temperature = r.temperature < 0 ? 0.0f : r.temperature > 1.5 ? 1.5f : (float)r.temperature;
    long want = r.max_completion >= 0 ? r.max_completion : r.max_tokens >= 0 ? r.max_tokens : cfg->max_reply;
    int max_new = want < (long)e->ctx_limit - 1 - n ? (int)want : (int)e->ctx_limit - 1 - n;
    uint32_t seed = r.has_seed ? (uint32_t)r.seed : (uint32_t)st->served + 1;
    Out o = {{0}, 0, fd, r.stream, st->served + 1, {0}, 0, 0, cfg->model};
    const char* finish = "stop";
    double t0 = now_s();
    if (r.stream) {
        static const char head[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                   "Connection: close\r\n\r\n";
        static const char first[] = "{\"role\":\"assistant\",\"content\":\"\"}";
        o.gone = net_send(fd, head, sizeof(head) - 1) != 0;
        chunk(&o, first, sizeof(first) - 1, NULL, 0);
    }
#ifdef GARLIC_SPEC
    spec_stats_reset();
#endif
    int failed = generate(cfg, st, ids, n, max_new, temperature, seed, &o, &finish);
#ifdef GARLIC_SPEC
    if (!failed && spec_active(e)) {
        char line[300];
        spec_stats(e, line, sizeof(line));
        say("server: %s", line);
        spec_prof_log();
    }
#endif
    if (failed) say("server: %s", e->error), cached = snap_n = 0;
    if (r.stream) {
        if (!failed) {
            if (o.npend) {   // a character the reply ended in the middle of
                Buf d = {0};
                buf_puts(&d, "{\"content\":");
                json_str(&d, (const char*)o.pend, o.npend);
                buf_puts(&d, "}");
                chunk(&o, d.p, d.n, NULL, 0);
                free(d.p);
            }
            chunk(&o, "{}", 2, finish, n);
            if (!o.gone) net_send(fd, "data: [DONE]\n\n", 14);
        } else if (!o.gone) {   // (the headers are out: the error as an event, not a stream that just ends)
            Buf b = {0};
            buf_puts(&b, "data: {\"error\":{\"message\":");
            json_str(&b, e->error, strlen(e->error));
            buf_puts(&b, ",\"type\":\"server_error\"}}\n\n");
            if (b.p) net_send(fd, b.p, b.n);
            free(b.p);
        }
    } else if (failed) {
        reply_error(fd, 500, "server_error", e->error);
    } else {
        Buf b = {0};
        buf_printf(&b, "{\"id\":\"chatcmpl-%d\",\"object\":\"chat.completion\",\"created\":%d,\"model\":\"%s\","
                       "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":", st->served + 1,
                   CREATED, cfg->model);
        json_str(&b, o.text.p ? o.text.p : "", o.text.n);
        buf_printf(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                       "\"total_tokens\":%d}}", finish, n, o.completion, n + o.completion);
        reply_json(fd, 200, &b);
        free(b.p);
    }
    if (!failed) {
        double dt = now_s() - t0;
        say("server: %d messages, prompt %d tokens, reply %d tokens (%s%s%s) in %.1f s (%.1f tokens/s)", r.n, n,
            o.completion, finish, r.stream ? ", streamed" : "", o.gone ? ", client gone" : "", dt,
            dt > 0 ? o.completion / dt : 0.0);
    }
    free(o.text.p);
    free(ids);
    request_free(&r);
}

// ---- decisions (the strands decider) -------------------------------------------------------------------------
// POST /v1/systemone, as aikit's bin/systemone.py: a model folder with a decider.bin (pc/convert_decider.py) answers
// "choice" and "noul" questions about a state. Each question's prompt is the state, the question and its options
// one per line; the pointer head scores the final hidden state at the end of each option's line against the one at
// the end of the prompt. The prompt runs in pieces that end where those states are read; the state goes in once
// and its DeltaNet state is put back (cfg->snap) before each question.

#define DEC_MAXQ 32           // questions per request
#define DEC_MAXO 64           // options per question

typedef struct {
    uint32_t hidden, rows, max_tokens;
    float temp[2];            // choice, noul
    float *norm_w, *norm_b, *qw, *qb, *kw, *kb;
    char model[64];           // the folder it came from
} Head;

static Head head;

// The loaded model's head, read once per model. 0 = there is one.
static int head_load(const char* model) {
    if (head.qw && !strcmp(head.model, model)) return 0;
    free(head.norm_w);
    memset(&head, 0, sizeof(head));
    char p[160];
    snprintf(p, sizeof(p), MODELS_DIR "/%s/decider.bin", model);
    int f = open(p, O_RDONLY);
    if (f < 0) return -1;
    uint8_t h[24];
    int ok = read(f, h, 24) == 24 && !memcmp(h, "PDEC", 4);
    if (ok) {
        memcpy(&head.hidden, h + 4, 12), memcpy(head.temp, h + 16, 8);
        size_t H = head.hidden, R = head.rows, n = 2 * H + 2 * R * H + 2 * R;
        float* w = H && R ? malloc(n * 4) : NULL;
        ok = w && read(f, w, n * 4) == (ssize_t)(n * 4);
        if (ok) {
            head.norm_w = w, head.norm_b = w + H, head.qw = w + 2 * H, head.qb = head.qw + R * H;
            head.kw = head.qb + R, head.kb = head.kw + R * H;
            snprintf(head.model, sizeof(head.model), "%s", model);
        } else
            free(w);
    }
    close(f);
    if (!ok) memset(&head, 0, sizeof(head));
    return ok ? 0 : -1;
}

typedef struct {
    Buf name, instr;
    int type;                 // 0 choice, 1 noul, -1 neither
    int n;                    // options
    Buf key[DEC_MAXO], desc[DEC_MAXO];
    int too_many;
    Buf text;                 // the prompt's question part
    size_t span[DEC_MAXO][2]; // each option line's bytes in text
} Question;

typedef struct {
    Buf state, model;
    Question* q;
    int n, too_many, bad;
} Decide;

static int crit_field(Json* j, const char* key, void* user) {
    Question* q = user;
    if (q->n == DEC_MAXO) {
        q->too_many = 1;
        return j_skip(j);
    }
    int i = q->n++;
    buf_puts(&q->key[i], key);
    return j_peek(j) == '"' ? j_str(j, &q->desc[i]) : j_skip(j);   // (null or anything else: no description)
}

// noul: the options "false" and "true", described as the criteria say, else as decide.py's NOUL_CRITERIA
static void noul_options(Question* q) {
    static const char* def[2] = {"the statement does not hold for this state", "the statement holds for this state"};
    Buf key[2] = {{0}, {0}}, desc[2] = {{0}, {0}};
    for (int o = 0; o < 2; o++) {
        buf_puts(&key[o], o ? "true" : "false");
        int k = -1;
        for (int i = 0; i < q->n; i++)
            if (q->key[i].p && !strcmp(q->key[i].p, key[o].p)) k = i;
        if (k < 0) buf_puts(&desc[o], def[o]);
        else if (q->desc[k].p) buf_puts(&desc[o], q->desc[k].p);
    }
    for (int i = 0; i < q->n; i++) free(q->key[i].p), free(q->desc[i].p), q->key[i] = q->desc[i] = (Buf){0};
    q->key[0] = key[0], q->key[1] = key[1], q->desc[0] = desc[0], q->desc[1] = desc[1];
    q->n = 2, q->too_many = 0;
}

static int question_field(Json* j, const char* key, void* user) {
    Question* q = user;
    if (!strcmp(key, "type")) {
        Buf t = {0};
        if (j_peek(j) != '"') return j_skip(j);
        if (!j_str(j, &t)) return 0;
        q->type = t.p && !strcmp(t.p, "choice") ? 0 : t.p && !strcmp(t.p, "noul") ? 1 : -1;
        free(t.p);
        return 1;
    }
    if (!strcmp(key, "instructions")) return j_peek(j) == '"' ? j_str(j, &q->instr) : j_skip(j);
    if (!strcmp(key, "criteria")) return j_peek(j) == '{' ? j_object(j, crit_field, q) : j_skip(j);
    return j_skip(j);
}

static int questions_field(Json* j, const char* key, void* user) {
    Decide* r = user;
    if (r->n == DEC_MAXQ) {
        r->too_many = 1;
        return j_skip(j);
    }
    Question* q = &r->q[r->n++];
    buf_puts(&q->name, key);
    q->type = -1;
    if (j_peek(j) != '{') return r->bad = 1, j_skip(j);
    if (!j_object(j, question_field, q)) return 0;
    if (q->type == 1) noul_options(q);
    return 1;
}

static int decide_field(Json* j, const char* key, void* user) {
    Decide* r = user;
    if (!strcmp(key, "state")) {
        if (j_peek(j) == '"') return j_str(j, &r->state);
        const char* s = j->p;   // anything else: its JSON text
        if (!j_skip(j)) return 0;
        buf_put(&r->state, s, j->p - s);
        return 1;
    }
    if (!strcmp(key, "model")) return j_peek(j) == '"' ? j_str(j, &r->model) : j_skip(j);
    if (!strcmp(key, "questions")) return j_peek(j) == '{' ? j_object(j, questions_field, r) : j_skip(j);
    return j_skip(j);
}

static int is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

// s without the white space at both ends (Python's strip)
static void put_stripped(Buf* b, const char* s, size_t n) {
    while (n && is_space(*s)) s++, n--;
    while (n && is_space(s[n - 1])) n--;
    buf_put(b, s, n);
}

// The question part of the prompt (decide.py _render): the option lines' spans in q->span
static void dec_render(Question* q) {
    Buf* t = &q->text;
    buf_printf(t, "<question type=\"%s\">\n%s\n", q->type ? "noul" : "choice",
               q->type ? "Decide whether the statement is true of the state." : "Select exactly one option.");
    put_stripped(t, q->instr.p, q->instr.n);
    buf_puts(t, "\n<options>\n");
    for (int i = 0; i < q->n; i++) {
        q->span[i][0] = t->n;
        buf_printf(t, "%d. ", i + 1);
        buf_put(t, q->key[i].p ? q->key[i].p : "", q->key[i].n);
        const char* d = q->desc[i].p ? q->desc[i].p : "";
        for (int first = 1; *d;) {   // the description's words, one space between them
            while (is_space(*d)) d++;
            const char* w = d;
            while (*d && !is_space(*d)) d++;
            if (d > w) buf_puts(t, first ? " \xe2\x80\x94 " : " "), buf_put(t, w, d - w), first = 0;
        }
        q->span[i][1] = t->n;
        buf_puts(t, "\n");
    }
    buf_puts(t, "</options>\n</question>\n<answer>");
}

// The pointer head over hidden[0..n] (the option ends, then the prompt's end): the probability of each option
static void dec_head(const float* hidden, int n, float temp, double* prob) {
    uint32_t H = head.hidden, R = head.rows;
    float* x = malloc((size_t)(n + 1) * H * 4);
    float* q = malloc(R * 4);
    float* wq = calloc(H, 4);
    for (int i = 0; i <= n; i++) {   // LayerNorm (eps 1e-5)
        const float* h = hidden + (size_t)i * H;
        double m = 0, v = 0;
        for (uint32_t k = 0; k < H; k++) m += h[k];
        m /= H;
        for (uint32_t k = 0; k < H; k++) v += (h[k] - m) * (h[k] - m);
        float s = (float)(1.0 / sqrt(v / H + 1e-5));
        for (uint32_t k = 0; k < H; k++) x[(size_t)i * H + k] = (float)(h[k] - m) * s * head.norm_w[k] + head.norm_b[k];
    }
    const float* last = x + (size_t)n * H;
    double bq = 0;
    for (uint32_t r = 0; r < R; r++) {   // q = Wq x + bq; then k_i . q = x_i . (Wk^T q) + bk . q
        const float* w = head.qw + (size_t)r * H;
        double s = head.qb[r];
        for (uint32_t k = 0; k < H; k++) s += w[k] * last[k];
        q[r] = (float)s, bq += head.kb[r] * s;
        const float* wk = head.kw + (size_t)r * H;
        for (uint32_t k = 0; k < H; k++) wq[k] += q[r] * wk[k];
    }
    double scale = sqrt((double)R) * temp, top = -1e300, sum = 0;
    for (int i = 0; i < n; i++) {
        double s = bq;
        for (uint32_t k = 0; k < H; k++) s += x[(size_t)i * H + k] * wq[k];
        prob[i] = s / scale;
        if (prob[i] > top) top = prob[i];
    }
    for (int i = 0; i < n; i++) sum += prob[i] = exp(prob[i] - top);
    for (int i = 0; i < n; i++) prob[i] /= sum;
    free(x), free(q), free(wq);
}

static void decide_free(Decide* r) {
    for (int i = 0; i < r->n; i++) {
        Question* q = &r->q[i];
        free(q->name.p), free(q->instr.p), free(q->text.p);
        for (int k = 0; k < DEC_MAXO; k++) free(q->key[k].p), free(q->desc[k].p);
    }
    free(r->q), free(r->state.p), free(r->model.p);
}

static void strands_systemone(ServerConfig* cfg, int fd, const char* body, size_t len) {
    Decide r = {{0}, {0}, calloc(DEC_MAXQ, sizeof(Question)), 0, 0, 0};
    Json j = {body, body + len, 0};
    char why[160] = "";
    if (!r.q || !j_object(&j, decide_field, &r) || j_peek(&j) != -1) snprintf(why, sizeof(why), "the body is not valid JSON");
    else if (!r.n) snprintf(why, sizeof(why), "questions must name at least one question");
    else if (r.too_many) snprintf(why, sizeof(why), "at most %d questions", DEC_MAXQ);
    for (int i = 0; !why[0] && i < r.n; i++) {
        Question* q = &r.q[i];
        const char* name = q->name.p ? q->name.p : "";
        if (r.bad || !q->instr.n) snprintf(why, sizeof(why), "question '%.60s' needs instructions", name);
        else if (q->type < 0) snprintf(why, sizeof(why), "question '%.60s': strands answers noul and choice", name);
        else if (q->too_many) snprintf(why, sizeof(why), "question '%.60s': at most %d options", name, DEC_MAXO);
        else if (q->n < 2) snprintf(why, sizeof(why), "question '%.60s': a choice needs at least two options", name);
    }
    if (why[0]) {
        reply_error(fd, 400, "invalid_request_error", why);
        decide_free(&r);
        return;
    }
    if (switch_model(cfg, fd, r.model.p)) {
        decide_free(&r);
        return;
    }
    if (head_load(cfg->model)) {
        reply_error(fd, 400, "invalid_request_error", "the loaded model is not a decider (no decider.bin)");
        decide_free(&r);
        return;
    }
    Engine* e = cfg->eng;
    double t0 = now_s();
    int window = (int)(head.max_tokens < e->ctx_limit ? head.max_tokens : e->ctx_limit - 1);
    uint32_t* ids = malloc((size_t)window * 4 * (DEC_MAXQ + 1));
    uint32_t* qids = ids + window;   // each question's tokens (window each)
    int nq[DEC_MAXQ], longest = 0;
    for (int i = 0; i < r.n && ids; i++) {
        dec_render(&r.q[i]);
        nq[i] = tok_encode(cfg->tok, r.q[i].text.p, qids + (size_t)i * window, window);
        if (nq[i] > longest) longest = nq[i];
    }
    Buf st = {0};
    buf_puts(&st, "<state>\n");
    put_stripped(&st, r.state.p ? r.state.p : "", r.state.n);
    buf_puts(&st, "\n</state>\n");
    int ns = 0, budget = window - longest;   // a long state loses its end
    if (ids && budget > 0) {
        uint32_t* all = malloc(((size_t)st.n + 1) * 4);   // (at most a token per byte)
        int n = all ? tok_encode(cfg->tok, st.p, all, (int)st.n + 1) : 0;
        ns = n < budget ? n : budget;
        if (all) memcpy(ids, all, (size_t)ns * 4);
        free(all);
    }
    free(st.p);
    if (!ids || budget <= 0 || longest >= window) {
        reply_error(fd, ids ? 400 : 500, ids ? "invalid_request_error" : "server_error",
                    ids ? "the questions do not fit the model's window" : "out of memory");
        free(ids);
        decide_free(&r);
        return;
    }
    // The state once; before each question its DeltaNet state again (snap), else the state again
    cached = snap_n = 0;   // (the chat's cache is overwritten)
    uint32_t next;
    int failed = 0, total = 0, saved = 0;
    float* hidden = malloc((size_t)(DEC_MAXO + 1) * head.hidden * 4);
    double prob[DEC_MAXO];
    Buf b = {0};
    buf_puts(&b, "{\"model\":");
    json_str(&b, cfg->model, strlen(cfg->model));
    buf_puts(&b, ",\"answers\":{");
    engine_reset(e);
    failed = !hidden || (ns && engine_run(e, ids, ns, 0, 0.0f, 0, &next));
    saved = !failed && ns && cfg->snap && !engine_state_copy(e, cfg->snap, 1);
    for (int i = 0; !failed && i < r.n; i++) {
        Question* q = &r.q[i];
        const uint32_t* t = qids + (size_t)i * window;
        if (i) {
            if (saved) failed = engine_state_copy(e, cfg->snap, 0) != 0;
            else engine_reset(e), failed = ns && engine_run(e, ids, ns, 0, 0.0f, 0, &next);
        }
        // Each option's last token wholly inside its line, then the prompt's end: run up to it, read the final norm
        int from = 0, at = 0;
        size_t pos = 0;   // the bytes before token at
        for (int o = 0; !failed && o <= q->n; o++) {
            int end = nq[i] - 1;
            if (o < q->n) {
                size_t start = q->span[o][0], stop = q->span[o][1], p = pos;
                end = -1;
                for (int k = at; k < nq[i]; k++) {
                    const uint8_t* piece;
                    size_t len = (size_t)tok_piece(cfg->tok, t[k], &piece);
                    if (p >= start && p + len <= stop) end = k;
                    if (p + len >= stop) break;
                    p += len;
                }
                if (end < from) {
                    snprintf(e->error, sizeof(e->error), "option %d of '%.60s' has no token of its own", o + 1,
                             q->name.p ? q->name.p : "");
                    failed = 1;
                    break;
                }
            }
            if (engine_run(e, t + from, end + 1 - from, ns + from, 0.0f, 0, &next)) {
                failed = 1;
                break;
            }
            const volatile float* x = (const volatile float*)(uintptr_t)e->xn;
            for (uint32_t k = 0; k < head.hidden; k++) hidden[(size_t)o * head.hidden + k] = x[k];
            for (; at <= end; at++) {
                const uint8_t* piece;
                pos += (size_t)tok_piece(cfg->tok, t[at], &piece);
            }
            from = end + 1;
        }
        if (failed) break;
        total += ns + nq[i];
        dec_head(hidden, q->n, head.temp[q->type], prob);
        buf_puts(&b, i ? "," : "");
        json_str(&b, q->name.p ? q->name.p : "", q->name.n);
        if (q->type == 1) {
            buf_printf(&b, ":{\"type\":\"noul\",\"noul\":%.17g}", prob[1]);
            continue;
        }
        int best = 0;
        for (int o = 1; o < q->n; o++)
            if (prob[o] > prob[best]) best = o;
        buf_puts(&b, ":{\"type\":\"choice\",\"choice\":");
        json_str(&b, q->key[best].p ? q->key[best].p : "", q->key[best].n);
        buf_puts(&b, ",\"probabilities\":{");
        for (int o = 0; o < q->n; o++) {
            buf_puts(&b, o ? "," : "");
            json_str(&b, q->key[o].p ? q->key[o].p : "", q->key[o].n);
            buf_printf(&b, ":%.17g", prob[o]);
        }
        buf_printf(&b, "},\"confidence\":%.17g}", (q->n * prob[best] - 1) / (q->n - 1));
    }
    if (failed) {
        say("server: systemone: %s", e->error);
        reply_error(fd, 500, "server_error", e->error[0] ? e->error : "out of memory");
    } else {
        buf_printf(&b, "},\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}", total);
        reply_json(fd, 200, &b);
        say("server: systemone: %d questions, %d tokens in %.2f s", r.n, total, now_s() - t0);
    }
    free(b.p), free(hidden), free(ids);
    decide_free(&r);
}

// ---- decisions (Clef-Flash) ----------------------------------------------------------------------------------------
// POST /v1/systemone for a model folder with a clef.bin (pc/convert_clef.py): the prompt of joint_schema_model.py
// encode_record (the state, then every question with its options), once through the backbone; every position's
// final-norm state goes to the joint schema head (clef.c), which gives each option its logit. The answers as
// systemone_answer: noul, choice and score.

#define CLEF_MAXQ 64          // questions per request
#define CLEF_MAXO 64          // options per question
#define CLEF_MAX_TOKENS 16384 // encode_record's max_length

static const char CLEF_SYSTEM[] =
    "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that "
    "field's allowed options.";

// A JSON string as Python's json.dumps(ensure_ascii=False) writes it
static void py_str(Buf* b, const char* s, size_t n) {
    buf_put(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const char* e = c == '"' ? "\\\"" : c == '\\' ? "\\\\" : c == '\n' ? "\\n" : c == '\r' ? "\\r" : c == '\t' ? "\\t"
                      : c == 8 ? "\\b" : c == 12 ? "\\f" : NULL;
        if (e) buf_puts(b, e);
        else if (c < 0x20) buf_printf(b, "\\u%04x", c);
        else buf_put(b, (const char*)&c, 1);
    }
    buf_put(b, "\"", 1);
}

// A JSON number as Python writes what json.loads made of it: integers as they are, floats as repr
static void py_num(Buf* b, const char* s, size_t n) {
    if (!memchr(s, '.', n) && !memchr(s, 'e', n) && !memchr(s, 'E', n)) {
        buf_put(b, s, n);
        return;
    }
    char t[64], o[64];
    snprintf(t, sizeof(t), "%.*s", (int)n, s);
    double v = strtod(t, NULL);
    if (!isfinite(v)) {
        buf_puts(b, v != v ? "NaN" : v > 0 ? "Infinity" : "-Infinity");
        return;
    }
    int p = 1;
    for (; p < 17; p++) {   // the shortest that reads back the same
        snprintf(o, sizeof(o), "%.*e", p - 1, v);
        if (strtod(o, NULL) == v) break;
    }
    snprintf(o, sizeof(o), "%.*e", p - 1, v);
    int ex = atoi(strchr(o, 'e') + 1);
    if (v != 0 && (ex < -4 || ex >= 16)) {   // 1.5e-05, 1e+16: mantissa without a lone ".0"
        char* e = strchr(o, 'e');
        buf_put(b, o, e - o);
        buf_printf(b, "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
        return;
    }
    snprintf(o, sizeof(o), "%.*f", p - 1 - ex > 0 ? p - 1 - ex : 0, v);
    buf_puts(b, o);
    if (!strchr(o, '.')) buf_puts(b, ".0");
}

typedef struct {
    Buf key, val;
} Pair;

static int pair_cmp(const void* a, const void* b) {
    const Pair *x = a, *y = b;
    size_t n = x->key.n < y->key.n ? x->key.n : y->key.n;
    int c = memcmp(x->key.p ? x->key.p : "", y->key.p ? y->key.p : "", n);
    return c ? c : (x->key.n > y->key.n) - (x->key.n < y->key.n);
}

// The value at j as json.dumps(json.loads(it), ensure_ascii=False, separators=(",", ":"), sort_keys=True). 1 = ok
static int j_canon(Json* j, Buf* out) {
    int c = j_peek(j);
    if (c == '"') {
        Buf s = {0};
        int ok = j_str(j, &s);
        if (ok) py_str(out, s.p ? s.p : "", s.n);
        free(s.p);
        return ok;
    }
    if (c == '[') {
        if (++j->depth > 64) return 0;
        j->p++;
        buf_puts(out, "[");
        if (!j_eat(j, ']')) {
            int first = 1;
            do {
                if (!first) buf_puts(out, ",");
                first = 0;
                if (!j_canon(j, out)) return 0;
            } while (j_eat(j, ','));
            if (!j_eat(j, ']')) return 0;
        }
        buf_puts(out, "]");
        j->depth--;
        return 1;
    }
    if (c == '{') {
        if (++j->depth > 64) return 0;
        j->p++;
        Pair* kv = NULL;
        int n = 0, cap = 0, ok = 1;
        if (!j_eat(j, '}')) {
            do {
                if (n == cap) {
                    Pair* p = realloc(kv, sizeof(Pair) * (cap = cap ? cap * 2 : 8));
                    if (!p) {
                        ok = 0;
                        break;
                    }
                    kv = p;
                }
                kv[n] = (Pair){{0}, {0}};
                ok = j_str(j, &kv[n].key) && j_eat(j, ':') && j_canon(j, &kv[n].val);
                n++;
            } while (ok && j_eat(j, ','));
            ok = ok && j_eat(j, '}');
        }
        if (ok) {
            qsort(kv, n, sizeof(Pair), pair_cmp);
            buf_puts(out, "{");
            for (int i = 0; i < n; i++) {
                if (i && !pair_cmp(&kv[i - 1], &kv[i])) continue;   // (a key twice: json.loads keeps the last)
                if (i) buf_puts(out, ",");
                py_str(out, kv[i].key.p ? kv[i].key.p : "", kv[i].key.n);
                buf_puts(out, ":");
                int k = i;
                while (k + 1 < n && !pair_cmp(&kv[k], &kv[k + 1])) k++;
                buf_put(out, kv[k].val.p ? kv[k].val.p : "", kv[k].val.n);
            }
            buf_puts(out, "}");
        }
        for (int i = 0; i < n; i++) free(kv[i].key.p), free(kv[i].val.p);
        free(kv);
        j->depth--;
        return ok;
    }
    const char* s = j->p;
    if (!j_skip(j)) return 0;
    if (c == 't' || c == 'f' || c == 'n') buf_put(out, s, j->p - s);
    else py_num(out, s, j->p - s);
    return 1;
}

// render(value): a string as it is, anything else as JSON
static int j_render(Json* j, Buf* out) { return j_peek(j) == '"' ? j_str(j, out) : j_canon(j, out); }

typedef struct {
    Buf id, instr;            // instr: render(instructions), "" = none
    int type;                 // 0 noul, 1 choice, 2 score, -1 neither
    int has_crit, crit_kind;  // criteria: '{', '[' or another JSON value; has_crit: it is not empty / null / false
    int n;                    // options, in the prompt's order
    Buf key[CLEF_MAXO], desc[CLEF_MAXO];   // option id; its description as JSON ("" = None)
    int given[CLEF_MAXO];     // choice: the criteria's order of each prompt option (the answer's order)
    int too_many;
    int span[2], opt[CLEF_MAXO][2];
} ClefQ;

typedef struct {
    Buf model, state;
    int has_model, has_state;
    ClefQ* q;
    int n, too_many, not_object;
} ClefReq;

static int clef_crit_field(Json* j, const char* key, void* user) {
    ClefQ* q = user;
    if (q->n == CLEF_MAXO) return q->too_many = 1, j_skip(j);
    int i = q->n++;
    buf_puts(&q->key[i], key);
    if (j_peek(j) == 'n') return j_skip(j);   // null: no description
    return j_canon(j, &q->desc[i]);
}

static int clef_question_field(Json* j, const char* key, void* user) {
    ClefQ* q = user;
    if (!strcmp(key, "type")) {
        Buf t = {0};
        if (j_peek(j) != '"') return j_skip(j);
        if (!j_str(j, &t)) return 0;
        q->type = !t.p ? -1 : !strcmp(t.p, "noul") ? 0 : !strcmp(t.p, "choice") ? 1 : !strcmp(t.p, "score") ? 2 : -1;
        free(t.p);
        return 1;
    }
    if (!strcmp(key, "instructions")) {
        q->instr.n = 0;
        if (j_peek(j) == 'n') return j_skip(j);
        return j_render(j, &q->instr);
    }
    if (!strcmp(key, "criteria")) {
        int c = j_peek(j);
        q->crit_kind = c;
        q->n = 0;
        if (c == '{') {
            if (!j_object(j, clef_crit_field, q)) return 0;
            q->has_crit = q->n > 0;
            return 1;
        }
        if (c == '[') {   // score: the levels 0, 1, ... described by the items
            j->p++;
            if (j_eat(j, ']')) return 1;
            do {
                if (q->n == CLEF_MAXO) {
                    q->too_many = 1;
                    if (!j_skip(j)) return 0;
                    continue;
                }
                int i = q->n++;
                buf_printf(&q->key[i], "%d", i);
                if (j_peek(j) == 'n') {
                    if (!j_skip(j)) return 0;
                } else if (!j_canon(j, &q->desc[i]))
                    return 0;
            } while (j_eat(j, ','));
            q->has_crit = q->n > 0;
            return j_eat(j, ']');
        }
        const char* s = j->p;
        if (!j_skip(j)) return 0;
        q->has_crit = !(c == 'n' || c == 'f' || (c == '"' && j->p - s == 2) || (c == '0' && j->p - s == 1));
        return 1;
    }
    return j_skip(j);
}

static int clef_questions_field(Json* j, const char* key, void* user) {
    ClefReq* r = user;
    if (r->n == CLEF_MAXQ) return r->too_many = 1, j_skip(j);
    ClefQ* q = &r->q[r->n++];
    buf_puts(&q->id, key);
    q->type = -1;
    if (j_peek(j) != '{') return r->not_object = 1, j_skip(j);
    return j_object(j, clef_question_field, q);
}

static int clef_field(Json* j, const char* key, void* user) {
    ClefReq* r = user;
    if (!strcmp(key, "state")) return r->has_state = 1, r->state.n = 0, j_render(j, &r->state);
    if (!strcmp(key, "model")) {
        r->has_model = j_peek(j) == '"';
        return r->has_model ? j_str(j, &r->model) : j_skip(j);
    }
    if (!strcmp(key, "questions")) {
        if (j_peek(j) != '{') return j_skip(j);
        return j_object(j, clef_questions_field, r);
    }
    return j_skip(j);
}

// question_options: noul true then false (the defaults, else the criteria's), choice by key, score by level
static void clef_options(ClefQ* q) {
    if (q->type == 0) {
        static const char* def[2] = {"\"The proposition is true or the answer is yes.\"",
                                     "\"The proposition is false or the answer is no.\""};
        Buf key[2] = {{0}, {0}}, desc[2] = {{0}, {0}};
        for (int o = 0; o < 2; o++) {
            buf_puts(&key[o], o ? "false" : "true");
            int k = -1;
            for (int i = 0; q->crit_kind == '{' && i < q->n; i++)
                if (q->key[i].p && !strcmp(q->key[i].p, key[o].p)) k = i;
            if (k < 0) buf_puts(&desc[o], def[o]);
            else if (q->desc[k].n) buf_put(&desc[o], q->desc[k].p, q->desc[k].n);
        }
        for (int i = 0; i < CLEF_MAXO; i++) free(q->key[i].p), free(q->desc[i].p), q->key[i] = q->desc[i] = (Buf){0};
        q->key[0] = key[0], q->key[1] = key[1], q->desc[0] = desc[0], q->desc[1] = desc[1];
        q->n = 2, q->too_many = 0;
        return;
    }
    for (int i = 0; i < q->n; i++) q->given[i] = i;
    if (q->type == 1)   // sorted by key (insertion sort: few options), keeping where each came from
        for (int i = 1; i < q->n; i++)
            for (int k = i; k > 0; k--) {
                Pair a = {q->key[k - 1], {0}}, b = {q->key[k], {0}};
                if (pair_cmp(&a, &b) <= 0) break;
                Buf t = q->key[k];
                q->key[k] = q->key[k - 1], q->key[k - 1] = t;
                t = q->desc[k], q->desc[k] = q->desc[k - 1], q->desc[k - 1] = t;
                int g = q->given[k];
                q->given[k] = q->given[k - 1], q->given[k - 1] = g;
            }
}

static void clef_req_free(ClefReq* r) {
    for (int i = 0; r->q && i < r->n; i++) {
        ClefQ* q = &r->q[i];
        free(q->id.p), free(q->instr.p);
        for (int k = 0; k < CLEF_MAXO; k++) free(q->key[k].p), free(q->desc[k].p);
    }
    free(r->q), free(r->model.p), free(r->state.p);
}

static Clef clef;
static char clef_model[64];

// GPU memory is write-combined: the CPU reads it fast only with streaming loads, so each row once, into memory it caches
static void wc_copy(void* dst, const void* src, size_t n) {
#ifdef __SSE4_1__
    if (!((uintptr_t)dst & 15) && !((uintptr_t)src & 15)) {
        __m128i* d = dst;
        __m128i* s = (__m128i*)(uintptr_t)src;
        size_t k = n / 64;
        for (size_t i = 0; i < k; i++, d += 4, s += 4) {
            __m128i a = _mm_stream_load_si128(s), b = _mm_stream_load_si128(s + 1);
            __m128i c = _mm_stream_load_si128(s + 2), e = _mm_stream_load_si128(s + 3);
            _mm_store_si128(d, a), _mm_store_si128(d + 1, b), _mm_store_si128(d + 2, c), _mm_store_si128(d + 3, e);
        }
        memcpy(d, s, n - k * 64);
        return;
    }
#endif
    memcpy(dst, src, n);
}

static void clef_rows_cb(void* user, const float* x, const float* y, int n, int pos0) {
    static float* buf;
    static size_t cap;
    Clef* c = user;
    if (!c->msum) y = NULL;   // (a head loaded again after server_clef_init: the projection on the CPU)
    size_t nx = (size_t)n * c->hidden, ny = y ? (size_t)n * c->width : 0;
    if (nx + ny > cap) {
        free(buf);
        buf = malloc(sizeof(float) * (nx + ny));
        cap = buf ? nx + ny : 0;
    }
    if (!buf) {
        clef_rows(c, x, y, n, pos0);
        return;
    }
    wc_copy(buf, x, sizeof(float) * nx);
    if (y) wc_copy(buf + nx, y, sizeof(float) * ny);
    clef_rows(c, buf, y ? buf + nx : NULL, n, pos0);
}

int server_clef_init(ServerConfig* cfg, const char* id) {
    Engine* e = cfg->eng;
    char p[160];
    snprintf(p, sizeof(p), MODELS_DIR "/%s/clef.bin", id);
    clef_free(&clef);
    clef_model[0] = 0;
    e->rows_mat = 0;
    if (clef_load(&clef, p)) return say("clef: %s", clef.error), -1;
    snprintf(clef_model, sizeof(clef_model), "%s", id);
    uint64_t W = clef.width, D = clef.hidden, addr = engine_alloc(e, W * D + W * D / 16);
    if (!addr || clef_memory_q8(&clef, (int8_t*)(uintptr_t)addr, (uint16_t*)(uintptr_t)(addr + W * D)))
        return say("clef: no GPU memory for the memory projection"), -1;
    e->rows_mat = engine_add_matrix(e, addr, (uint32_t)W, (uint32_t)D, W * D);
    say("clef: head loaded, memory projection on the GPU (%s)", e->rows_mat ? "q8" : "no: on the CPU");
    return e->rows_mat ? 0 : -1;
}

// Python's round(x, 4), as json.dumps writes the float
static void num4(Buf* b, double x) {
    char t[32];
    snprintf(t, sizeof(t), "%.4f", x);
    size_t n = strlen(t);
    while (n > 1 && t[n - 1] == '0' && t[n - 2] != '.') n--;
    if (!strcmp(t, "-0.0000")) snprintf(t, sizeof(t), "-0.0"), n = 4;
    buf_put(b, t, n);
}

// appends the tokens of text (cfg->encode); the count, or -1 when they do not fit in max
static int clef_text(ServerConfig* cfg, uint32_t* ids, int n, int max, const char* text) {
    if (n < 0) return -1;
    int m = cfg->encode(ids, n, max, text);
    return m >= max && *text ? -1 : m;
}

static void clef_systemone(ServerConfig* cfg, int fd, const char* body, size_t len) {
    ClefReq r = {{0}, {0}, 0, 0, calloc(CLEF_MAXQ, sizeof(ClefQ)), 0, 0, 0};
    Json j = {body, body + len, 0};
    char why[160] = "";
    if (!r.q || !j_object(&j, clef_field, &r) || j_peek(&j) != -1) snprintf(why, sizeof(why), "the body is not valid JSON");
    else if (!r.has_model || !r.has_state) snprintf(why, sizeof(why), "model and state are required");
    else if (!r.n || r.not_object) snprintf(why, sizeof(why), "at least one question is required");
    else if (r.too_many) snprintf(why, sizeof(why), "at most %d questions", CLEF_MAXQ);
    for (int i = 0; !why[0] && i < r.n; i++) {
        ClefQ* q = &r.q[i];
        const char* name = q->id.p ? q->id.p : "";
        if (q->type < 0) snprintf(why, sizeof(why), "%.60s: type must be noul, choice, or score", name);
        else if (q->type && !q->has_crit) snprintf(why, sizeof(why), "%.60s: criteria must not be empty", name);
        else if (q->type && q->crit_kind != (q->type == 1 ? '{' : '['))
            snprintf(why, sizeof(why), "%.60s: criteria must be %s", name, q->type == 1 ? "an object" : "a list");
        else if (q->too_many) snprintf(why, sizeof(why), "%.60s: at most %d options", name, CLEF_MAXO);
        else clef_options(q);
    }
    if (why[0]) {
        reply_error(fd, 400, "invalid_request_error", why);
        clef_req_free(&r);
        return;
    }
    if (clef.blob == NULL || strcmp(clef_model, cfg->model)) {
        clef_free(&clef);
        char p[160];
        snprintf(p, sizeof(p), MODELS_DIR "/%s/clef.bin", cfg->model);
        clef_model[0] = 0;
        if (clef_load(&clef, p)) {
            reply_error(fd, 500, "server_error", clef.error);
            clef_req_free(&r);
            return;
        }
        snprintf(clef_model, sizeof(clef_model), "%s", cfg->model);
    }
    Engine* e = cfg->eng;
    tune(e);   // (/data/garlic_prof.txt: the prompt's time per kernel in the log)
    double t0 = now_s();
    int window = (int)(CLEF_MAX_TOKENS < e->ctx_limit ? CLEF_MAX_TOKENS : e->ctx_limit);
    uint32_t* ids = malloc(sizeof(uint32_t) * ((size_t)window * 2 + 16));
    uint32_t* schema = ids ? ids + window + 8 : NULL;
    int ns = 0, np = 0;
    Buf t = {0};
    if (ids) ns = clef_text(cfg, schema, ns, window, "\n\nSCHEMA FIELDS:\n");
    for (int i = 0; ids && ns >= 0 && i < r.n; i++) {   // the schema, its spans from its own start
        ClefQ* q = &r.q[i];
        t.n = 0;
        buf_printf(&t, "\nFIELD %d\nID: ", i + 1);
        buf_put(&t, q->id.p ? q->id.p : "", q->id.n);
        buf_printf(&t, "\nTYPE: %s\nINSTRUCTION: ", q->type == 0 ? "noul" : q->type == 1 ? "choice" : "score");
        ns = clef_text(cfg, schema, ns, window, t.p);
        q->span[0] = ns;
        ns = clef_text(cfg, schema, ns, window, q->instr.n ? q->instr.p : q->id.p ? q->id.p : "");
        q->span[1] = ns;
        ns = clef_text(cfg, schema, ns, window, "\nALLOWED OPTIONS:\n");
        for (int o = 0; ns >= 0 && o < q->n; o++) {
            t.n = 0;
            buf_printf(&t, "OPTION %d: ", o + 1);
            ns = clef_text(cfg, schema, ns, window, t.p);
            q->opt[o][0] = ns;
            t.n = 0;   // render(semantics), sorted keys: "description" < "option_id"
            buf_puts(&t, "{");
            if (q->desc[o].n) buf_puts(&t, "\"description\":"), buf_put(&t, q->desc[o].p, q->desc[o].n), buf_puts(&t, ",");
            buf_puts(&t, "\"option_id\":");
            py_str(&t, q->key[o].p ? q->key[o].p : "", q->key[o].n);
            buf_puts(&t, "}");
            ns = clef_text(cfg, schema, ns, window, t.p);
            q->opt[o][1] = ns;
            ns = clef_text(cfg, schema, ns, window, "\n");
        }
        ns = clef_text(cfg, schema, ns, window, "END FIELD\n");
    }
    // the prefix, the state (cut to what fits), the schema, the suffix
    if (ids && ns >= 0) {
        ids[np++] = cfg->im_start;
        np = clef_text(cfg, ids, np, window, "system\n");
        np = clef_text(cfg, ids, np, window, CLEF_SYSTEM);
        if (np >= 0 && np + 2 < window) ids[np++] = cfg->im_end;
        np = clef_text(cfg, ids, np, window, "\n");
        if (np >= 0 && np + 2 < window) ids[np++] = cfg->im_start;
        np = clef_text(cfg, ids, np, window, "user\nSTATE:\n");
    }
    uint32_t suffix[64];
    int nx = 0;
    if (ids && ns >= 0 && np >= 0) {
        nx = clef_text(cfg, suffix, nx, 48, "\n");
        if (nx >= 0) suffix[nx++] = cfg->im_end;
        nx = clef_text(cfg, suffix, nx, 48, "\n");
        if (nx >= 0) suffix[nx++] = cfg->im_start;
        nx = clef_text(cfg, suffix, nx, 48, "assistant\n");
        if (nx >= 0) suffix[nx++] = cfg->think;
        nx = clef_text(cfg, suffix, nx, 48, "\n\n");
        if (nx >= 0) suffix[nx++] = cfg->think_end;
        nx = clef_text(cfg, suffix, nx, 48, "\n\nJOINT SCHEMA DECISIONS:");
    }
    int fixed = np + ns + nx, n = 0;
    if (!ids || ns < 0 || np < 0 || nx < 0 || fixed > window) {
        snprintf(why, sizeof(why), ids ? "the schema needs more than the %d tokens there are" : "out of memory", window);
        reply_error(fd, ids ? 400 : 500, ids ? "invalid_request_error" : "server_error", why);
        free(ids), free(t.p);
        clef_req_free(&r);
        return;
    }
    // the state: its tokens, at most what is left (the end of a long one goes)
    int room = window - fixed, st = cfg->encode(ids, np, np + room, r.state.p ? r.state.p : "");
    int off = st;   // the schema's first position
    memmove(ids + off, schema, sizeof(uint32_t) * ns);
    memcpy(ids + off + ns, suffix, sizeof(uint32_t) * nx);
    n = off + ns + nx;
    ClefQuestion* cq = calloc(r.n, sizeof(ClefQuestion));
    float* lex = NULL;
    float* logit = NULL;
    int no = 0;
    for (int i = 0; i < r.n; i++) no += r.q[i].n;
    if (cq) lex = calloc((size_t)no * clef.hidden + clef.hidden, sizeof(float)), logit = calloc(no, sizeof(float));
    int failed = !cq || !lex || !logit;
    float* row = lex ? lex + (size_t)no * clef.hidden : NULL;
    for (int i = 0, o = 0; !failed && i < r.n; o += r.q[i].n, i++) {
        ClefQ* q = &r.q[i];
        q->span[0] += off, q->span[1] += off;
        cq[i].type = q->type, cq[i].span[0] = q->span[0], cq[i].span[1] = q->span[1], cq[i].n = q->n;
        cq[i].opt = q->opt, cq[i].lex = lex + (size_t)o * clef.hidden, cq[i].logit = logit + o;
        for (int k = 0; k < q->n; k++) {   // the mean of the option's tokens' output embedding rows
            q->opt[k][0] += off, q->opt[k][1] += off;
            float* m = lex + (size_t)(o + k) * clef.hidden;
            for (int p = q->opt[k][0]; p < q->opt[k][1]; p++) {
                if (engine_head_row(e, ids[p], row)) {
                    snprintf(e->error, sizeof(e->error), "no lm_head row for token %u", ids[p]);
                    failed = 1;
                    break;
                }
                for (uint32_t d = 0; d < clef.hidden; d++) m[d] += row[d];
            }
            float inv = 1.0f / (float)(q->opt[k][1] - q->opt[k][0]);
            for (uint32_t d = 0; d < clef.hidden; d++) m[d] *= inv;
        }
    }
    uint32_t next;
    double t1 = 0, t2 = 0;
    if (!failed && clef_begin(&clef, n, cq, r.n)) snprintf(e->error, sizeof(e->error), "%s", clef.error), failed = 1;
    if (!failed) {
        cached = snap_n = 0;   // (the chat's cache is overwritten)
        engine_reset(e);
        e->rows_fn = clef_rows_cb, e->rows_user = &clef;
        failed = engine_run(e, ids, n, 0, 0.0f, 0, &next) != 0;
        e->rows_fn = NULL, e->rows_user = NULL;
        t1 = now_s();
        if (!failed && clef_decide(&clef, cq, r.n)) snprintf(e->error, sizeof(e->error), "%s", clef.error), failed = 1;
        t2 = now_s();
    }
    Buf b = {0};
    if (!failed) {
        buf_puts(&b, "{\"model\":");
        json_str(&b, r.model.p ? r.model.p : "", r.model.n);
        buf_puts(&b, ",\"answers\":{");
        for (int i = 0; i < r.n; i++) {
            ClefQ* q = &r.q[i];
            double p[CLEF_MAXO], top = -1e300, sum = 0;
            for (int k = 0; k < q->n; k++) top = cq[i].logit[k] > top ? cq[i].logit[k] : top;
            for (int k = 0; k < q->n; k++) sum += p[k] = exp(cq[i].logit[k] - top);
            for (int k = 0; k < q->n; k++) p[k] /= sum;
            buf_puts(&b, i ? "," : "");
            json_str(&b, q->id.p ? q->id.p : "", q->id.n);
            if (q->type == 0) {
                buf_puts(&b, ":{\"type\":\"noul\",\"noul\":"), num4(&b, p[0]), buf_puts(&b, "}");
                continue;
            }
            int at[CLEF_MAXO];   // the criteria's order: at[g] = the prompt option given g-th
            for (int k = 0; k < q->n; k++) at[q->given[k]] = k;
            if (q->type == 1) {
                int best = at[0];
                for (int g = 1; g < q->n; g++)
                    if (p[at[g]] > p[best]) best = at[g];
                buf_puts(&b, ":{\"type\":\"choice\",\"choice\":");
                json_str(&b, q->key[best].p ? q->key[best].p : "", q->key[best].n);
                buf_puts(&b, ",\"confidence\":"), num4(&b, p[best]);
            } else {
                double score = 0, conf = 0;
                for (int k = 0; k < q->n; k++) score += k * p[k], conf = p[k] > conf ? p[k] : conf;
                buf_puts(&b, ":{\"type\":\"score\",\"score\":"), num4(&b, score);
                buf_puts(&b, ",\"confidence\":"), num4(&b, conf);
                buf_puts(&b, ",\"legend\":{");
                for (int k = 0; k < q->n; k++) {
                    buf_printf(&b, "%s\"%d\":", k ? "," : "", k);
                    if (q->desc[k].n) buf_put(&b, q->desc[k].p, q->desc[k].n);
                    else buf_puts(&b, "null");
                }
                buf_puts(&b, "}");
            }
            buf_puts(&b, ",\"probabilities\":{");
            for (int g = 0; g < q->n; g++) {
                int k = at[g];
                buf_puts(&b, g ? "," : "");
                json_str(&b, q->key[k].p ? q->key[k].p : "", q->key[k].n);
                buf_puts(&b, ":"), num4(&b, p[k]);
            }
            buf_puts(&b, "}}");
        }
        buf_printf(&b, "},\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}", n);
        reply_json(fd, 200, &b);
        say("server: systemone (clef): %d questions, %d tokens in %.2f s (backbone %.2f, of it GPU %.2f; head %.2f)",
            r.n, n, t2 - t0, t1 - t0, e->pf_seconds, t2 - t1);
#ifdef GARLIC_SPEC
        if (e->prof_on) spec_prof_log();
#endif
    } else {
        say("server: systemone: %s", e->error);
        reply_error(fd, 500, "server_error", e->error[0] ? e->error : "out of memory");
    }
    free(b.p), free(t.p), free(ids), free(cq), free(lex), free(logit);
    clef_req_free(&r);
}

static int model_field(Json* j, const char* key, void* user) {
    return !strcmp(key, "model") && j_peek(j) == '"' ? j_str(j, user) : j_skip(j);
}

// The request's model first: a clef.bin in its folder answers as Clef, else the strands decider
static void systemone(ServerConfig* cfg, int fd, const char* body, size_t len) {
    Buf model = {0};
    Json j = {body, body + len, 0};
    if (!j_object(&j, model_field, &model)) {
        free(model.p);
        reply_error(fd, 400, "invalid_request_error", "the body is not valid JSON");
        return;
    }
    int bad = switch_model(cfg, fd, model.p);
    free(model.p);
    if (bad) return;
    char p[160];
    snprintf(p, sizeof(p), MODELS_DIR "/%s/clef.bin", cfg->model);
    int f = open(p, O_RDONLY);
    if (f >= 0) close(f);
    if (f >= 0) clef_systemone(cfg, fd, body, len);
    else strands_systemone(cfg, fd, body, len);
}

// ---- embeddings ---------------------------------------------------------------------------------------------------

typedef struct {
    Buf* in;            // the texts
    int n, cap;
    int not_text;       // input had token arrays (not supported)
    Buf model, format;
    long dims;          // "dimensions": the first this many, normalised again (Matryoshka); -1 = all
} Embed;

static int embed_input(Json* j, Embed* r) {
    Buf t = {0};
    if (j_peek(j) == '"') {
        if (!j_str(j, &t)) return 0;
    } else {
        r->not_text = 1;
        return j_skip(j);
    }
    if (r->n == r->cap) {
        int cap = r->cap ? r->cap * 2 : 8;
        Buf* m = realloc(r->in, cap * sizeof(Buf));
        if (!m) return free(t.p), 0;
        r->in = m, r->cap = cap;
    }
    if (!t.p) buf_puts(&t, "");
    r->in[r->n++] = t;
    return 1;
}

static int embed_field(Json* j, const char* key, void* user) {
    Embed* r = user;
    double v;
    if (j_peek(j) == 'n') return j_lit(j, "null");
    if (!strcmp(key, "input")) {
        if (!j_eat(j, '[')) return embed_input(j, r);
        if (j_eat(j, ']')) return 1;
        do {
            if (!embed_input(j, r)) return 0;
        } while (j_eat(j, ','));
        return j_eat(j, ']');
    }
    if (!strcmp(key, "model")) return j_peek(j) == '"' ? j_str(j, &r->model) : j_skip(j);
    if (!strcmp(key, "encoding_format")) return j_peek(j) == '"' ? j_str(j, &r->format) : j_skip(j);
    if (!strcmp(key, "dimensions")) {
        if (!j_num(j, &v)) return 0;
        r->dims = v < 1 ? 1 : (long)v;
        return 1;
    }
    return j_skip(j);
}

static void base64(Buf* b, const uint8_t* p, size_t n) {
    static const char a[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)p[i] << 16 | (i + 1 < n ? p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        char o[4] = {a[v >> 18], a[v >> 12 & 63], i + 1 < n ? a[v >> 6 & 63] : '=', i + 2 < n ? a[v & 63] : '='};
        buf_put(b, o, 4);
    }
}

// POST /v1/embeddings: input a string or an array of strings; floats or base64 (little-endian float32, as OpenAI)
static void embeddings(ServerConfig* cfg, int fd, const char* body, size_t len) {
    Embed r = {NULL, 0, 0, 0, {0}, {0}, -1};
    Json j = {body, body + len, 0};
    int ok = j_object(&j, embed_field, &r) && j_peek(&j) == -1;
    const char* why = !ok ? "the body is not valid JSON" : r.not_text ? "input: only strings (no token arrays)"
                    : !r.n ? "input is missing or empty" : NULL;
    int code = 400;
    const char* type = "invalid_request_error";
    if (!why && !cfg->embed_model[0]) why = "no embedding model on the console", code = 404, type = "model_not_found";
    if (!why && r.model.p && r.model.p[0] && strcmp(r.model.p, cfg->embed_model))
        why = "no such embedding model (GET /v1/models lists them)", code = 404, type = "model_not_found";
    int b64 = r.format.p && !strcmp(r.format.p, "base64");
    float* v = malloc(cfg->embed_dim * sizeof(float));
    if (!why && !v) why = "out of memory", code = 500, type = "server_error";
    Buf b = {0};
    int total = 0, dim = r.dims > 0 && r.dims < cfg->embed_dim ? (int)r.dims : cfg->embed_dim;
    double t0 = now_s();
    if (!why) buf_puts(&b, "{\"object\":\"list\",\"data\":[");
    for (int i = 0; !why && i < r.n; i++) {
        int nt = 0;
        if (cfg->embed(cfg, r.in[i].p, v, &nt)) {
            why = "the embedding failed", code = 500, type = "server_error";
            break;
        }
        total += nt;
        if (dim < cfg->embed_dim) {   // (Matryoshka: the first dims, unit length again)
            double s = 0;
            for (int k = 0; k < dim; k++) s += (double)v[k] * v[k];
            float f = s > 0 ? (float)(1.0 / sqrt(s)) : 0.0f;
            for (int k = 0; k < dim; k++) v[k] *= f;
        }
        buf_printf(&b, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":", i ? "," : "", i);
        if (b64) {
            buf_puts(&b, "\"");
            base64(&b, (const uint8_t*)v, dim * sizeof(float));
            buf_puts(&b, "\"");
        } else {
            buf_puts(&b, "[");
            for (int k = 0; k < dim; k++) buf_printf(&b, k ? ",%.7g" : "%.7g", (double)v[k]);
            buf_puts(&b, "]");
        }
        buf_puts(&b, "}");
    }
    if (why) {
        reply_error(fd, code, type, why);
    } else {
        buf_printf(&b, "],\"model\":\"%s\",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}", cfg->embed_model, total,
                   total);
        reply_json(fd, 200, &b);
        say("server: %d embeddings, %d tokens in %.2f s", r.n, total, now_s() - t0);
    }
    free(b.p), free(v);
    for (int i = 0; i < r.n; i++) free(r.in[i].p);
    free(r.in), free(r.model.p), free(r.format.p);
}

// ---- rerank -------------------------------------------------------------------------------------------------------

typedef struct {
    Embed docs;         // the documents (docs.model: the model)
    Buf query;
    long top_n;         // -1 = all
    int with_docs;      // return_documents
} Rerank;

static int rerank_field(Json* j, const char* key, void* user) {
    Rerank* r = user;
    double v;
    if (j_peek(j) == 'n') return j_lit(j, "null");
    if (!strcmp(key, "documents") || !strcmp(key, "texts")) return embed_field(j, "input", &r->docs);
    if (!strcmp(key, "model")) return embed_field(j, key, &r->docs);
    if (!strcmp(key, "query")) return j_peek(j) == '"' ? j_str(j, &r->query) : j_skip(j);
    if (!strcmp(key, "top_n")) {
        if (!j_num(j, &v)) return 0;
        r->top_n = v < 0 ? 0 : (long)v;
        return 1;
    }
    if (!strcmp(key, "return_documents")) {
        r->with_docs = j_peek(j) == 't';
        return j_skip(j);
    }
    return j_skip(j);
}

typedef struct {
    int index;
    float score;
} Ranked;

static int by_score(const void* a, const void* b) {
    float x = ((const Ranked*)a)->score, y = ((const Ranked*)b)->score;
    return x < y ? 1 : x > y ? -1 : ((const Ranked*)a)->index - ((const Ranked*)b)->index;
}

// POST /v1/rerank (and /rerank), as llama.cpp and Jina: query, documents (strings), top_n, return_documents ->
// results by relevance_score, highest first
static void rerank(ServerConfig* cfg, int fd, const char* body, size_t len) {
    Rerank r = {{NULL, 0, 0, 0, {0}, {0}, -1}, {0}, -1, 0};
    Json j = {body, body + len, 0};
    int ok = j_object(&j, rerank_field, &r) && j_peek(&j) == -1;
    const char* why = !ok ? "the body is not valid JSON" : r.docs.not_text ? "documents: only strings"
                    : !r.query.p ? "query is missing" : !r.docs.n ? "documents is missing or empty" : NULL;
    int code = 400;
    const char* type = "invalid_request_error";
    if (!why && !cfg->rerank_model[0]) why = "no rerank model on the console", code = 404, type = "model_not_found";
    if (!why && r.docs.model.p && r.docs.model.p[0] && strcmp(r.docs.model.p, cfg->rerank_model))
        why = "no such rerank model (GET /v1/models lists them)", code = 404, type = "model_not_found";
    Ranked* rk = malloc((r.docs.n ? r.docs.n : 1) * sizeof(Ranked));
    if (!why && !rk) why = "out of memory", code = 500, type = "server_error";
    int total = 0;
    double t0 = now_s();
    for (int i = 0; !why && i < r.docs.n; i++) {
        int nt = 0;
        rk[i].index = i;
        if (cfg->rerank(cfg, r.query.p, r.docs.in[i].p, &rk[i].score, &nt))
            why = "the rerank failed", code = 500, type = "server_error";
        total += nt;
    }
    if (why) {
        reply_error(fd, code, type, why);
    } else {
        qsort(rk, r.docs.n, sizeof(Ranked), by_score);
        int n = r.top_n >= 0 && r.top_n < r.docs.n ? (int)r.top_n : r.docs.n;
        Buf b = {0};
        buf_printf(&b, "{\"object\":\"list\",\"model\":\"%s\",\"results\":[", cfg->rerank_model);
        for (int i = 0; i < n; i++) {
            buf_printf(&b, "%s{\"index\":%d,\"relevance_score\":%.7g", i ? "," : "", rk[i].index, (double)rk[i].score);
            if (r.with_docs) {
                const Buf* d = &r.docs.in[rk[i].index];
                buf_puts(&b, ",\"document\":{\"text\":");
                json_str(&b, d->p, strlen(d->p));
                buf_puts(&b, "}");
            }
            buf_puts(&b, "}");
        }
        buf_printf(&b, "],\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}", total, total);
        reply_json(fd, 200, &b);
        free(b.p);
        say("server: rerank %d documents, %d tokens in %.2f s", r.docs.n, total, now_s() - t0);
    }
    free(rk);
    for (int i = 0; i < r.docs.n; i++) free(r.docs.in[i].p);
    free(r.docs.in), free(r.docs.model.p), free(r.docs.format.p), free(r.query.p);
}

// ---- one connection --------------------------------------------------------------------------------------------

typedef struct {
    int fd;
    char* buf;              // HEAD_MAX + SERVER_MAX_BODY + 1
    size_t len;
    size_t head;            // bytes of request line + headers (with the blank line), 0 = not complete yet
    size_t body;            // Content-Length
    double last;            // when the client last sent something
} Conn;

static void conn_close(Conn* c) {
    if (c->fd >= 0) sceNetSocketClose(c->fd);
    c->fd = -1, c->len = c->head = c->body = 0;
}

// The value of header name (case-insensitive) in the head, or NULL; *n gets its length.
static const char* header(const char* head, size_t hn, const char* name, size_t* n) {
    size_t k = strlen(name);
    const char* p = memchr(head, '\n', hn);
    const char* end = head + hn;
    while (p && p + 1 < end) {
        p++;
        const char* eol = memchr(p, '\n', end - p);
        if (!eol) break;
        if ((size_t)(eol - p) > k && p[k] == ':' && strncasecmp(p, name, k) == 0) {
            const char* v = p + k + 1;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            const char* e = eol;
            while (e > v && (e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) e--;
            *n = e - v;
            return v;
        }
        p = eol;
    }
    return NULL;
}

// The head is complete: checks the body's length. 0 = go on reading, -1 = answered with an error.
static int conn_head(Conn* c) {
    size_t n;
    const char* te = header(c->buf, c->head, "Transfer-Encoding", &n);
    if (te) {
        reply_error(c->fd, 400, "invalid_request_error", "chunked bodies are not supported: send Content-Length");
        return -1;
    }
    const char* cl = header(c->buf, c->head, "Content-Length", &n);
    c->body = 0;
    if (cl) {
        char t[24] = {0};
        memcpy(t, cl, n < 23 ? n : 23);
        char* e;
        unsigned long long v = strtoull(t, &e, 10);
        if (e == t || *e || v > SERVER_MAX_BODY) {
            reply_error(c->fd, 400, "invalid_request_error", "the body is too long (at most 2 MiB) or its length is invalid");
            return -1;
        }
        c->body = (size_t)v;
    } else if (strncmp(c->buf, "POST ", 5) == 0) {
        reply_error(c->fd, 400, "invalid_request_error", "a POST needs Content-Length");
        return -1;
    }
    return 0;
}

static void route(ServerConfig* cfg, ServerStatus* st, Conn* c) {
    char* sp1 = memchr(c->buf, ' ', c->head);
    char* sp2 = sp1 ? memchr(sp1 + 1, ' ', c->head - (sp1 + 1 - c->buf)) : NULL;
    if (!sp1 || !sp2) {
        reply_error(c->fd, 400, "invalid_request_error", "bad request line");
        return;
    }
    size_t mlen = sp1 - c->buf, plen = sp2 - (sp1 + 1);
    char* q = memchr(sp1 + 1, '?', plen);
    if (q) plen = q - (sp1 + 1);
    const char* path = sp1 + 1;
    int get = mlen == 3 && memcmp(c->buf, "GET", 3) == 0, post = mlen == 4 && memcmp(c->buf, "POST", 4) == 0;
    say("server: %.*s %.*s (%u bytes)", (int)mlen, c->buf, (int)plen, path, (unsigned)c->body);
    if (plen == 10 && memcmp(path, "/v1/models", 10) == 0) {
        if (get) models(cfg, c->fd);
        else reply_error(c->fd, 405, "method_not_allowed", "use GET for /v1/models");
    } else if (plen == 14 && memcmp(path, "/v1/embeddings", 14) == 0) {
        if (post) embeddings(cfg, c->fd, c->buf + c->head, c->body);
        else reply_error(c->fd, 405, "method_not_allowed", "use POST for /v1/embeddings");
    } else if ((plen == 10 && memcmp(path, "/v1/rerank", 10) == 0) || (plen == 7 && memcmp(path, "/rerank", 7) == 0)) {
        if (post) rerank(cfg, c->fd, c->buf + c->head, c->body);
        else reply_error(c->fd, 405, "method_not_allowed", "use POST for /v1/rerank");
    } else if (plen == 13 && memcmp(path, "/v1/systemone", 13) == 0) {
        if (post) systemone(cfg, c->fd, c->buf + c->head, c->body);
        else reply_error(c->fd, 405, "method_not_allowed", "use POST for /v1/systemone");
    } else if (plen == 20 && memcmp(path, "/v1/chat/completions", 20) == 0) {
        if (post) completions(cfg, st, c->fd, c->buf + c->head, c->body);
        else reply_error(c->fd, 405, "method_not_allowed", "use POST for /v1/chat/completions");
    } else
        reply_error(c->fd, 404, "invalid_request_error", "unknown path");
}

// One step of the open connection: reads what has arrived; a complete request is answered and the connection closed.
static void conn_step(ServerConfig* cfg, ServerStatus* st, Conn* c) {
    size_t want = c->head ? c->head + c->body : HEAD_MAX;
    for (int got = 0; c->len < want;) {   // all that has arrived (the loop around this sleeps when idle)
        int r = sceNetRecv(c->fd, c->buf + c->len, want - c->len, 0);
        if (r == NET_EAGAIN) {
            if (got) break;
            if (now_s() - c->last > IDLE_S) conn_close(c);
            return;
        }
        if (r <= 0) {   // closed by the client, or an error
            conn_close(c);
            return;
        }
        c->len += r, c->last = now_s(), got = 1;
        c->buf[c->len] = 0;
    }
    if (!c->head) {
        char* e = strstr(c->buf, "\r\n\r\n");
        if (!e) {
            if (c->len >= HEAD_MAX) {
                reply_error(c->fd, 400, "invalid_request_error", "headers too long");
                conn_close(c);
            }
            return;
        }
        c->head = e + 4 - c->buf;
        if (conn_head(c)) {
            conn_close(c);
            return;
        }
    }
    if (c->len < c->head + c->body) return;
    st->busy = 1;
    route(cfg, st, c);
    st->served++;
    st->busy = 0;
    conn_close(c);
}

int server_run(ServerConfig* cfg) {
    ServerStatus st = {0, 0, SERVER_PORT, ""};
    Conn c = {-1, NULL, 0, 0, 0, 0};
    engine_reset(cfg->eng);
    c.buf = malloc(HEAD_MAX + SERVER_MAX_BODY + 1);
    if (!c.buf) {
        snprintf(cfg->eng->error, sizeof(cfg->eng->error), "server: no memory for the request buffer");
        return -1;
    }
    int ls = net_listen(SERVER_PORT, cfg->eng->error, sizeof(cfg->eng->error));
    if (ls < 0) {
        free(c.buf);
        return -1;
    }
    leaving = 0, cached = snap_n = 0;
    cache = malloc((cfg->eng->ctx_limit + 32) * sizeof(uint32_t));
    if (!cache) {
        snprintf(cfg->eng->error, sizeof(cfg->eng->error), "server: no memory for the cache ids");
        sceNetSocketClose(ls);
        free(c.buf);
        return -1;
    }
    net_ip(st.ip);
    say("server: listening on %s:%d", st.ip[0] ? st.ip : "0.0.0.0", SERVER_PORT);
    double reopened = 0;
    for (int turn = 1;; turn++) {
        if (!st.ip[0] && turn % 120 == 0) net_ip(st.ip);
        if (c.fd < 0) {
            int fd = sceNetAccept(ls, NULL, NULL);
            if (fd < 0 && fd != NET_EAGAIN && now_s() - reopened > 2) {   // (the socket died: rest mode)
                say("server: accept failed (0x%08X), listening again", (unsigned)fd);
                sceNetSocketClose(ls);
                ls = net_listen(SERVER_PORT, cfg->eng->error, sizeof(cfg->eng->error));
                reopened = now_s();
                if (ls < 0) say("%s", cfg->eng->error);
            }
            if (fd >= 0) {
                net_nbio(fd);
                c.fd = fd, c.len = c.head = c.body = 0, c.last = now_s();
            }
        }
        if (c.fd >= 0) conn_step(cfg, &st, &c);
        if (leaving || cfg->frame(cfg->user, &st)) break;
    }
    conn_close(&c);
    sceNetSocketClose(ls);
    free(c.buf);
    free(cache);
    cache = NULL, cached = snap_n = 0;
    say("server: stopped after %d requests", st.served);
    return 0;
}
