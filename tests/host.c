// chat/server.c on this machine (tests/run.py): the console's socket calls on BSD sockets and a fake engine in place
// of the GPU. A connection is one end of a socketpair that the test passes over the control socket CTRL_FD, so no
// port is needed. The server stops when the test closes the control socket.
//
// The fake engine: after a prompt it draws the tokens of REPLY one by one, then the end of the turn. With SPEC=1 it
// answers as the MTP head does: engine_spec_step keeps up to two tokens more per call. A request with seed 666
// fails at its fifth engine call. Its "final norm" (the decider reads it) depends on the position and the token.

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/socket.h>
#include <orbis/Net.h>
#include <orbis/NetCtl.h>
#include <orbis/libkernel.h>

#include "server.h"
#include "ui.h"

#define REPLY "Hello from the fake engine: \"quoted\", ünïcödé, 日本語 and 😀.\nSecond line."
#define FAIL_SEED 670
#define HIDDEN 64

uint32_t* back;

void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

// ---- the console's calls -----------------------------------------------------------------------------------------

static int ctrl, ctrl_closed;

// sceNet errors are 0x80410100 | FreeBSD's errno (EAGAIN is 35 there)
static int net_error(void) { return (int)(0x80410100u | (errno == EAGAIN || errno == EWOULDBLOCK ? 35u : (unsigned)errno)); }

int sceNetInit(void) { return 0; }
int sceNetSocket(const char* name, int af, int type, int proto) {
    (void)name, (void)af, (void)type, (void)proto;
    return socket(AF_UNIX, SOCK_STREAM, 0);   // (a placeholder: connections come over ctrl)
}
int sceNetSetsockopt(int fd, int level, int name, const void* v, uint32_t n) {
    (void)level, (void)v, (void)n;
    if (name == 0x1200) fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);   // SO_NBIO
    return 0;
}
uint16_t sceNetHtons(uint16_t v) { return (uint16_t)(v << 8 | v >> 8); }
int sceNetBind(int fd, const OrbisNetSockaddr* a, uint32_t n) { (void)fd, (void)a, (void)n; return 0; }
int sceNetListen(int fd, int backlog) { (void)fd, (void)backlog; return 0; }

int sceNetAccept(int fd, OrbisNetSockaddr* a, uint32_t* n) {
    (void)fd, (void)a, (void)n;
    char x, cb[CMSG_SPACE(sizeof(int))];
    struct iovec io = {&x, 1};
    struct msghdr m = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = cb, .msg_controllen = sizeof(cb)};
    ssize_t r = recvmsg(ctrl, &m, MSG_DONTWAIT);
    if (r == 0) ctrl_closed = 1;
    if (r <= 0 || !CMSG_FIRSTHDR(&m)) {
        errno = EAGAIN;
        return net_error();
    }
    int got;
    memcpy(&got, CMSG_DATA(CMSG_FIRSTHDR(&m)), sizeof(int));
    send(ctrl, "k", 1, 0);   // (the test keeps its copy open until here: macOS loses a socket closed while on its way)
    return got;
}

int sceNetRecv(int fd, void* p, size_t n, int flags) {
    ssize_t r = recv(fd, p, n, flags);
    return r < 0 ? net_error() : (int)r;
}
int sceNetSend(int fd, const void* p, size_t n, int flags) {
    ssize_t r = send(fd, p, n, flags);
    return r < 0 ? net_error() : (int)r;
}
int sceNetSocketClose(int fd) { return close(fd); }
int sceNetCtlInit(void) { return 0; }
int sceNetCtlGetInfo(int code, OrbisNetCtlInfo* info) {
    (void)code;
    strcpy(info->ip_address, "127.0.0.1");
    return 0;
}

uint64_t sceKernelReadTsc(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
uint64_t sceKernelGetTscFrequency(void) { return 1000000000ull; }
int sceKernelUsleep(unsigned us) { return usleep(us); }

// ---- the fake engine ---------------------------------------------------------------------------------------------

static Tokenizer tok;
static uint32_t reply[256];
static int n_reply;
static int drawn;      // tokens of the reply drawn so far (the last one is fed next)
static int next_pos;   // the position that token goes to
static int spec;
static float xn[HIDDEN];

static int failing(Engine* e, uint32_t seed) {
    if (seed != FAIL_SEED) return 0;
    snprintf(e->error, sizeof(e->error), "fake GPU did not finish");
    return 1;
}

// the reply goes on: the token fed is the one drawn last, at the position after what was fed before
static int goes_on(uint32_t t, int pos) { return drawn > 0 && drawn <= n_reply && pos == next_pos && t == reply[drawn - 1]; }

static uint32_t draw(const Engine* e) {
    uint32_t t = drawn < n_reply ? reply[drawn] : e->eos;
    drawn++;
    return t;
}

void engine_reset(Engine* e) { (void)e, say("engine: reset"); }

int engine_state_copy(Engine* e, uint64_t buf, int save) {
    (void)e, (void)buf;
    say("engine: state %s", save ? "saved" : "put back");
    return 0;
}

int engine_run(Engine* e, const uint32_t* t, int n, int pos0, float temperature, uint32_t seed, uint32_t* next) {
    (void)temperature;
    if (pos0 + n > (int)e->ctx_limit) return snprintf(e->error, sizeof(e->error), "context full (%d tokens)", pos0 + n), -1;
    if (!(n == 1 && goes_on(t[0], pos0))) drawn = 0;   // (a prompt)
    if (failing(e, seed)) return -1;
    for (int k = 0; k < HIDDEN; k++)
        xn[k] = (float)(((uint32_t)(pos0 + n) * 2654435761u + t[n - 1] * 40503u + (uint32_t)k * 97u) % 2001) / 1000.0f - 1.0f;
    next_pos = pos0 + n;
    *next = draw(e);
    return 0;
}

int engine_head_row(const Engine* e, uint32_t token, float* dst) { (void)e, (void)token, (void)dst; return -1; }
uint64_t engine_alloc(Engine* e, uint64_t size) { (void)e, (void)size; return 0; }
uint32_t engine_add_matrix(Engine* e, uint64_t addr, uint32_t rows, uint32_t cols, uint64_t scales) {
    (void)e, (void)addr, (void)rows, (void)cols, (void)scales;
    return 0;
}

int spec_active(const Engine* e) { (void)e; return spec; }

int engine_spec_step(Engine* e, uint32_t t, int pos, float temperature, uint32_t seed, int max_new, uint32_t* out,
                     int* n_out, uint32_t* next) {
    (void)temperature;
    if (!goes_on(t, pos)) return snprintf(e->error, sizeof(e->error), "fake: token %u at %d is not the one drawn", t, pos), -1;
    if (failing(e, seed)) return -1;
    int k = 2;
    if (k > max_new - 1) k = max_new > 1 ? max_new - 1 : 0;
    if (k > n_reply - drawn) k = n_reply - drawn;
    for (int i = 0; i < k; i++) out[i] = reply[drawn++];
    *n_out = k;
    next_pos = pos + 1 + k;
    *next = draw(e);
    return 0;
}

void spec_stats(const Engine* e, char* buf, int n) { (void)e, snprintf(buf, n, "spec: fake"); }
void spec_stats_reset(void) {}
void spec_prof_log(void) {}
int spec_kmax(int k) { (void)k; return 2; }
float spec_theta(float theta) { (void)theta; return 0.5f; }

// ---- the app's side of the server (chat/main.c) ------------------------------------------------------------------

static int encode_into(uint32_t* ids, int n, int max, const char* text) { return n + tok_encode(&tok, text, ids + n, max - n); }

static int frame(void* user, const ServerStatus* st) {
    (void)user;
    if (!st->busy) usleep(300);
    return ctrl_closed;
}

static int load(ServerConfig* cfg, const char* id) {
    snprintf(cfg->eng->error, sizeof(cfg->eng->error), "fake: %s does not load", id);
    return -1;
}

// host <tokenizer.bin>; CTRL_FD: the control socket; MODEL: the loaded model's id; SPEC=1: the MTP head's path
int main(int argc, char** argv) {
    size_t size = 0;
    FILE* f = argc > 1 ? fopen(argv[1], "rb") : NULL;
    uint8_t* data = malloc(64 << 20);
    if (f) size = fread(data, 1, 64 << 20, f), fclose(f);
    if (!f || tok_load(&tok, data, size) || !getenv("CTRL_FD")) return fprintf(stderr, "host: no tokenizer or CTRL_FD\n"), 2;
    n_reply = tok_encode(&tok, REPLY, reply, 256);
    ctrl = atoi(getenv("CTRL_FD"));
    spec = getenv("SPEC") && atoi(getenv("SPEC"));
    signal(SIGPIPE, SIG_IGN);
    static Engine eng;
    eng.ctx_limit = eng.max_seq = 8192, eng.eos = 248046, eng.eos2 = 248044;   // (pc/convert_model.py IM_END, EOT)
    eng.hidden = HIDDEN, eng.xn = (uint64_t)(uintptr_t)xn;
    ServerConfig cfg = {.eng = &eng, .tok = &tok, .im_start = 248045, .im_end = 248046, .think = 248068,
                        .think_end = 248069, .max_reply = 3000, .encode = encode_into, .frame = frame, .load = load,
                        .snap = 1};
    snprintf(cfg.model, sizeof(cfg.model), "%s", getenv("MODEL") ? getenv("MODEL") : MODEL_ID);
    if (server_run(&cfg)) return fprintf(stderr, "host: %s\n", eng.error), 1;
    return 0;
}
