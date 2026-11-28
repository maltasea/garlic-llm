#!/usr/bin/env python3
"""Tests on this machine, without the console: chat/tokenizer.c and chat/server.c built with cc and its sanitizers,
the server with a fake engine in place of the GPU (tests/host.c). Needs cc and Python 3.9, nothing else.

  python3 tests/run.py [--fuzz=N]
      1. the tokenizer on the texts of tests/ref.json: Hugging Face's ids, and no byte of a text lost
      2. the server's requests, once token by token and once on the MTP head's path: replies, streams, errors, limits,
         the cache between requests
      3. N random or broken requests (default 500): every answer is JSON, a decider's probabilities sum to 1
      The sanitizers' findings fail a run. The binaries and logs are in build/tests.
  .venv/bin/python tests/run.py --ref=models/Qwen3.5-2B/tokenizer.json
      writes tests/ref.json again from Hugging Face's tokenizer (needs the tokenizers package)
"""
import http.client
import json
import os
import random
import re
import socket
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHAT = ROOT / "chat"
OUT = ROOT / "build" / "tests"
TOKENIZER = CHAT / "assets" / "tokenizer.bin"
REF = HERE / "ref.json"
MODEL = "qwen3.5-9b"   # chat/server.h MODEL_ID
REPLY = "Hello from the fake engine: \"quoted\", ünïcödé, 日本語 and 😀.\nSecond line."   # tests/host.c REPLY

# ---- the texts ----------------------------------------------------------------------------------------------------

# Where chat/tokenizer.c is known to differ from Hugging Face (every byte still there):
LONG_WORD = "a" * 511 + " " + "b" * 513       # a piece over 512 bytes is encoded in parts: other ids where a part ends
LONG_RULE = "word " * 50 + "\n" * 5 + "─" * 600
CIRCLED = "abc123def456 3.14e-10 0xDEADBEEF 1,000,000 ½ ¼ x² ①②③ ٣٤٥ १२३ 123"   # numbers outside ASCII and Latin-1
UNNORMALISED = "é ä (NFD forms) and é ä (NFC)"                        # no NFC before encoding
APPROX = [LONG_WORD, LONG_RULE, CIRCLED, UNNORMALISED]

TEXTS = APPROX + [
    REPLY,
    "Hello, world! How are you today?",
    "The capital of France is Paris. It's 21°C; I'd say that's nice, isn't it?",
    "Über die Brücke fährt ein Zug — schön, daß es so ist. Größe: 3,5 m²; Preis 1.234,56 €.",
    "def f(x):\n    return x ** 2 + 3.14159\n\n\nprint(f(10))  # 100\n",
    "  leading spaces\n\ttab\tseparated\t\tvalues  \n\n\n   trailing   ",
    "line1\r\nline2\r\n\r\nline3",
    "URL: https://example.com/path/to/file_name-v2.tar.gz?query=1&x=%20y#frag",
    "Привет, мир! Как дела? Это тест на русском языке, 12345.",
    "こんにちは世界。今日は天気がいいですね、散歩に行きましょう!",
    "你好,世界!今天天气很好。我们去公园吧 123 次。",
    "I ❤️ this 👍🏽 so much 😀😀 ✅ ☺️ 1️⃣ 🇩🇪 👨‍👩‍👧",
    "x" * 600,
    "=" * 700,
    "-" * 520 + "\n" + "text",
    " " * 600 + "end",
    "0123456789" * 60,
    "naïve café résumé coöperate Ångström Zürich",
    "हिंदी भाषा में एक वाक्य। สวัสดีครับ ภาษาไทย. العربية لغة جميلة. עברית שפה יפה",
    "<state>\n- foo: bar\n</state>\n<question type=\"choice\">\nSelect exactly one option.\n<options>\n"
    "1. yes — the statement holds\n2. no\n</options>\n</question>\n<answer>",
    "{\"key\": \"value\", \"list\": [1, 2, 3], \"nested\": {\"a\": null, \"b\": true}}",
    "it's I'M they'RE we'VE he'LL she'D don'T 'tis 'sup",
    "tabs\t\t\tand  spaces   mixed \t \n \t end",
    "Symbols: @#$%^&*()_+-=[]{}|;':\",./<>?` ~ ¡¿ «» „“ ‚‘ … – — · • ° ± × ÷ µ ¶ § © ® ™",
    " non-breaking space and em space​zero-width",
    "Ａ Ｂ Ｃ full-width ｆｏｏ",
    "", " ", "\n", "a",
]


def texts():
    """TEXTS and a hundred random ones (--ref: they are kept in ref.json)."""
    rnd = random.Random(1)
    letters = list("abcdefghij KLMNO 0123 \n\t.,;:!?'\"-_()[]{}<>/\\@#äöüßéñ中文日本語😀❤️—…")
    return TEXTS + ["".join(rnd.choice(letters) for _ in range(rnd.randint(1, 120))) for _ in range(100)]


M1 = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Say hello. Größe 3,5 m² — ok?"}]
LONG = [{"role": "user", "content": "=" * 700 + "\n" + "x" * 600 + "\n" + " " * 600 + "end " + "─" * 300}]
# Prompts whose length the server reports (usage.prompt_tokens), as the chat template renders them
PROMPTS = {"plain": M1, "long": LONG, "parts": [{"role": "user", "content": "ab"}],
           "escapes": [{"role": "user", "content": "😀 é \n\t\"q\" / � x"}]}


def rendered(messages):
    """Qwen3.5's chat template with an empty think block (chat/server.c render)."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def write_ref(path):
    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(path)

    def ids(t):
        return hf.encode(t, add_special_tokens=False).ids
    rows = ",\n".join(json.dumps([t, ids(t)], separators=(",", ":")) for t in texts())
    prompts = json.dumps({k: len(ids(rendered(m))) for k, m in PROMPTS.items()})
    REF.write_text('{"prompts": %s,\n"texts": [\n%s\n]}\n' % (prompts, rows))
    print(f"{REF}: {len(texts())} texts, {len(PROMPTS)} prompts")


# ---- checks -------------------------------------------------------------------------------------------------------

failed = []


def check(name, ok, detail=""):
    if not ok:
        failed.append(name)
        print(f"FAIL {name}: {str(detail)[:400]}")


def build(name, sources, *flags):
    exe = OUT / name
    cmd = [os.environ.get("CC", "cc"), "-O1", "-g", "-fsanitize=address,undefined", "-Wall", f"-I{HERE}", f"-I{CHAT}",
           *flags, *map(str, sources), "-lm", "-o", str(exe)]
    subprocess.run(cmd, check=True)
    return exe


def tokenizer(ref):
    exe = build("tok", [HERE / "tok.c", CHAT / "tokenizer.c"])
    given = b"".join(t.encode() + b"\0" for t, _ in ref["texts"])
    lines = subprocess.run([str(exe), str(TOKENIZER)], input=given, capture_output=True, check=True).stdout.decode()
    lines = lines.split("\n")
    differ = 0
    for (text, ids), line in zip(ref["texts"], lines):
        check(f"tokenizer keeps every byte of {text[:40]!r}", not line.startswith("!"))
        mine = [int(x) for x in line.lstrip("! ").split()]
        differ += mine != ids
        check(f"tokenizer ids of {text[:40]!r}", mine == ids or text in APPROX, (mine[:12], ids[:12]))
    return f"tokenizer: {len(ref['texts'])} texts, {differ} differ from Hugging Face as known"


class Server:
    """tests/host.c running; a connection is one end of a socketpair passed to it over a control socket."""

    def __init__(self, name, **env):
        self.ctrl, theirs = socket.socketpair()
        self.ctrl.settimeout(60)
        self.log = OUT / f"{name}.log"
        self.proc = subprocess.Popen([str(OUT / "host"), str(TOKENIZER)], cwd=OUT, pass_fds=[theirs.fileno()],
                                     stderr=open(self.log, "w"),
                                     env=dict(os.environ, CTRL_FD=str(theirs.fileno()), **env))
        theirs.close()

    def connect(self):
        mine, theirs = socket.socketpair()
        socket.send_fds(self.ctrl, [b"x"], [theirs.fileno()])
        if not self.ctrl.recv(1):   # (its answer: it has the socket now)
            sys.exit(f"the server stopped: see {self.log}")
        theirs.close()
        mine.settimeout(60)
        return mine

    def request(self, method, path, body=None):
        """(status, the reply's bytes); body: bytes as they are, anything else as JSON."""
        c = http.client.HTTPConnection("host")
        c.sock = self.connect()
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        try:
            c.request(method, path, data, {} if data is None else {"Content-Type": "application/json"})
        except (BrokenPipeError, ConnectionResetError):   # (answered before the whole body was sent)
            pass
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, out

    def json(self, method, path, body=None):
        status, out = self.request(method, path, body)
        return status, json.loads(out)

    def chat(self, messages, **more):
        return self.json("POST", "/v1/chat/completions", dict(messages=messages, **more))

    def stream(self, messages, **more):
        """(status, the events' data)."""
        status, out = self.request("POST", "/v1/chat/completions", dict(messages=messages, stream=True, **more))
        return status, [e[6:] for e in out.decode().split("\n\n") if e.startswith("data: ")]

    def raw(self, data, pieces=0, wait=True):
        """Bytes straight to the socket (in pieces of that many bytes); the reply, or nothing without wait."""
        c = self.connect()
        for i in range(0, len(data), pieces or len(data)):
            c.sendall(data[i:i + (pieces or len(data))])
        out = b""
        while wait:
            got = c.recv(65536)
            if not got:
                break
            out += got
        c.close()
        return out

    def fed(self):
        """Tokens of the last prompt that went to the engine (the rest was in its cache)."""
        return int(re.findall(r"feeding (\d+)", self.log.read_text(errors="replace"))[-1])

    def stop(self, name):
        self.ctrl.close()   # (the server stops when its control socket closes)
        try:
            code = self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = "no end"
        log = self.log.read_text(errors="replace")
        check(f"{name}: the server ended well", code == 0, f"exit {code}, see {self.log}")
        check(f"{name}: no sanitizer finding", "Sanitizer" not in log and "runtime error" not in log, self.log)


def requests(ref, name, **env):
    s = Server(name, **env)
    n = 0

    def ok(what, cond, detail=""):
        nonlocal n
        n += 1
        check(f"{name}: {what}", cond, detail)

    code, j = s.json("GET", "/v1/models")
    ok("models", code == 200 and j["data"][0]["id"] == MODEL, j)

    code, j = s.chat(M1)
    choice = j["choices"][0]
    ok("reply", code == 200 and choice["message"]["content"] == REPLY and choice["finish_reason"] == "stop", j)
    ok("prompt_tokens", j["usage"]["prompt_tokens"] == ref["prompts"]["plain"], j["usage"])
    reply_tokens = len(dict(map(tuple, ref["texts"]))[REPLY])
    ok("completion_tokens", j["usage"]["completion_tokens"] == reply_tokens, j["usage"])

    code, events = s.stream(M1)
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    ok("stream", code == 200 and text == REPLY and events[-1] == "[DONE]" and
       chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["completion_tokens"] == reply_tokens,
       events[-2:])

    code, events = s.stream(M1, seed=666)
    last = json.loads(events[-1]) if events and events[-1] != "[DONE]" else {}
    ok("stream: an engine error is an event", last.get("error", {}).get("message") == "fake GPU did not finish", events[-2:])
    code, j = s.chat(M1, seed=666)
    ok("an engine error is 500", code == 500 and j["error"]["message"] == "fake GPU did not finish", (code, j))

    code, j = s.chat(M1, max_tokens=3)
    ok("max_tokens", j["choices"][0]["finish_reason"] == "length" and j["usage"]["completion_tokens"] == 3, j)
    code, j = s.chat(M1, max_completion_tokens=2, max_tokens=9)
    ok("max_completion_tokens wins", j["usage"]["completion_tokens"] == 2, j)
    code, j = s.chat(M1, max_tokens=0)
    ok("max_tokens 0", code == 200 and j["choices"][0]["message"]["content"] == "", j)

    code, j = s.chat(LONG)   # (pieces over 512 bytes: a few ids more than Hugging Face's, see APPROX)
    ok("long runs are whole in the prompt", abs(j["usage"]["prompt_tokens"] - ref["prompts"]["long"]) <= 4, j)
    parts = [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "b"}]
    code, j = s.chat([{"role": "user", "content": parts}])
    ok("content parts", code == 200 and j["usage"]["prompt_tokens"] == ref["prompts"]["parts"], j)
    body = b'{"messages":[{"role":"user","content":"\\ud83d\\ude00 \\u00e9 \\n\\t\\"q\\" \\/ \\ud83d x"}]}'
    code, j = s.json("POST", "/v1/chat/completions", body)
    ok("JSON escapes and surrogates", code == 200 and j["usage"]["prompt_tokens"] == ref["prompts"]["escapes"], j)

    one = b'{"role":"user","content":"x"}'
    for what, body, want in [
        ("bad JSON", b'{"messages":[', 400), ("text after the JSON", b'{"messages":[' + one + b']} x', 400),
        ("no messages", b'{}', 400), ("empty messages", b'{"messages":[]}', 400), ("not an object", b'[1,2]', 400),
        ("nesting too deep", b'{"x":' + b'[' * 100 + b']' * 100 + b',"messages":[' + one + b']}', 400),
        ("unknown fields", b'{"tools":[{"a":{"b":[1,2.5e3,true,null]}}],"top_p":0.9,"messages":[' + one + b'],"n":1}', 200),
        ("null fields", b'{"temperature":null,"max_tokens":null,"stream":null,"messages":[{"role":"user","content":null}]}', 200),
        ("empty body", b'', 400), ("binary body", bytes(range(256)) * 4, 400),
    ]:
        code, j = s.json("POST", "/v1/chat/completions", body)
        ok(what, code == want, (code, j))

    for what, method, path, body, want in [
        ("405", "GET", "/v1/chat/completions", None, 405), ("404", "GET", "/nope", None, 404),
        ("unknown model", "POST", "/v1/chat/completions", dict(messages=M1, model="no-such-model"), 404),
        ("embeddings without a model", "POST", "/v1/embeddings", dict(input="x"), 404),
        ("rerank without a model", "POST", "/v1/rerank", dict(query="q", documents=["a"]), 404),
        ("systemone without a decider", "POST", "/v1/systemone",
         dict(state="s", questions={"q": {"type": "noul", "instructions": "is it?"}}), 400),
        ("prompt over the context", "POST", "/v1/chat/completions",
         dict(messages=[{"role": "user", "content": "word " * 300000}]), 400),
        ("body over 2 MiB", "POST", "/v1/chat/completions", b"x" * ((2 << 20) + 1), 400),
    ]:
        code, j = s.json(method, path, body)
        ok(what, code == want and (code == 200 or "error" in j), (code, j))

    post = b"POST /v1/chat/completions HTTP/1.1\r\n"
    for what, data in [("chunked body", post + b"Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n"),
                       ("POST without a length", post + b"\r\n"),
                       ("headers too long", b"GET /v1/models HTTP/1.1\r\nX: " + b"a" * 20000 + b"\r\n\r\n"),
                       ("bad request line", b"garbage\r\n\r\n")]:
        out = s.raw(data)
        ok(what, out.startswith(b"HTTP/1.1 400"), out[:80])
    s.raw(post + b"Content-Length: 100\r\n\r\n{", wait=False)   # (a client that leaves in the middle)
    body = json.dumps({"messages": M1}).encode()
    out = s.raw(post + f"content-length: {len(body)}\r\n\r\n".encode() + body, pieces=7)
    ok("a request in small pieces", out.startswith(b"HTTP/1.1 200") and b"fake engine" in out, out[:80])

    # the cache: the conversation goes on (only the new turn is fed); the same prompt again, or another reply after
    # it (the state before the last prompt's last token is put back, the rest fed)
    code, j1 = s.chat(M1)
    more = M1 + [{"role": "assistant", "content": REPLY}, {"role": "user", "content": "And again?"}]
    code, j2 = s.chat(more)
    n1, n2 = j1["usage"]["prompt_tokens"], j2["usage"]["prompt_tokens"]
    ok("the conversation goes on: only the new turn is fed", s.fed() == n2 - n1 - reply_tokens, (s.fed(), n1, n2))
    s.chat(M1)
    code, j = s.chat(M1)
    ok("the same prompt again: its last token is fed", s.fed() == 1 and j["choices"][0]["message"]["content"] == REPLY,
       (s.fed(), j))
    code, j3 = s.chat(M1 + [{"role": "assistant", "content": "Something else."}, {"role": "user", "content": "And again?"}])
    ok("another reply: fed from the last prompt's last token", s.fed() == j3["usage"]["prompt_tokens"] - n1 + 1,
       (s.fed(), n1, j3))
    ok("still answering", j3["choices"][0]["message"]["content"] == REPLY, j3)
    s.stop(name)
    return n


# ---- random and broken requests -------------------------------------------------------------------------------------

WORDS = ["alpha", "beta", "", " ", "\n", "ünï", "日本", "😀", "a b  c", "x" * 40, "—", "1.", "\t", "</options>", "true",
         "false", "the statement holds", "0", "\\", "\"", "é" * 300, "=" * 600, "\r\n"]


def fuzz(count):
    rnd = random.Random(7)
    hidden, rows = 64, 8   # (tests/host.c HIDDEN)
    folder = OUT / "models" / "dec"
    folder.mkdir(parents=True, exist_ok=True)
    weights = [rnd.uniform(-1, 1) for _ in range(2 * hidden + 2 * rows * hidden + 2 * rows)]
    (folder / "decider.bin").write_bytes(b"PDEC" + struct.pack("<IIIff", hidden, rows, 4096, 0.8, 1.0) +
                                         struct.pack(f"<{len(weights)}f", *weights))
    (folder / "model.idx").write_bytes(b"x")
    s = Server("fuzz", MODEL="dec")

    def words(n=4):
        return "".join(rnd.choice(WORDS) + rnd.choice([" ", "", "\n"]) for _ in range(rnd.randint(0, n)))

    def question():
        kind = rnd.choice(["choice", "choice", "noul", "other", None])
        q = {"type": kind} if kind else {}
        if rnd.random() < 0.9:
            q["instructions"] = words(6) or "x"
        if rnd.random() < 0.8:
            q["criteria"] = {(words(1).strip() or "k") + str(i): rnd.choice([words(5), None, 3, words(1)])
                             for i in range(rnd.choice([0, 1, 2, 2, 3, 5, 9, 64, 65]))}
            if kind == "noul" and rnd.random() < 0.5:
                q["criteria"] = {"true": words(3), "false": words(3)}
        return q

    answers = 0
    for _ in range(count):
        pick = rnd.random()
        if pick < 0.6:
            path = "/v1/systemone"
            body = {"state": rnd.choice([words(30), {"a": [1, 2, {"b": words(3)}]}, None, 5]),
                    "questions": {f"q{i}": question() for i in range(rnd.choice([0, 1, 1, 2, 3, 32, 33]))}}
            if rnd.random() < 0.1:
                body["model"] = rnd.choice(["dec", "nope", ""])
        elif pick < 0.8:
            path = "/v1/chat/completions"
            body = {"messages": [{"role": rnd.choice(["user", "system", "assistant", "tool", 3]),
                                  "content": rnd.choice([words(20), None, [{"type": "text", "text": words(3)}], 7])}
                                 for _ in range(rnd.randint(0, 5))],
                    "stream": rnd.choice([True, False]), "max_tokens": rnd.choice([0, 1, 5, 100, -3, 1e12]),
                    "temperature": rnd.choice([0, 0.7, 2, -1]), "seed": rnd.choice([1, 2, 666, 667, 669, -5, 2 ** 40])}
        elif pick < 0.9:
            path = "/v1/embeddings"
            body = {"input": rnd.choice([words(5), [words(3)] * 3, [1, 2], None]), "dimensions": rnd.choice([0, 3, None])}
        else:
            path = "/v1/rerank"
            body = {"query": words(3), "documents": rnd.choice([[words(5)], [], None, "x"]), "top_n": rnd.choice([0, 1, -1])}
        data = bytearray(json.dumps(body, ensure_ascii=rnd.random() < 0.5).encode())
        for _ in range(rnd.randint(1, 4) if rnd.random() < 0.3 else 0):   # broken on purpose
            at, how = rnd.randrange(len(data) + 1), rnd.random()
            data += b" " * (at == len(data))
            if how < 0.4:
                data[at] = rnd.randrange(256)
            elif how < 0.7:
                del data[at:at + rnd.randint(1, 20)]
            else:
                data[at:at] = rnd.choice([b'"', b"\\", b"{", b"[", b"\\u", b"\\ud83d", b"]", b"}", b",", b":", b"\0", b"1e999"])
        code, out = s.request("POST", path, bytes(data))
        try:
            if out.startswith(b"data: "):
                [json.loads(e[6:]) for e in out.decode().split("\n\n") if e.startswith("data: {")]
                continue
            j = json.loads(out)
        except ValueError:
            check("fuzz: the answer is JSON", False, (bytes(data[:200]), out[:200]))
            continue
        for a in j["answers"].values() if path == "/v1/systemone" and code == 200 else []:
            answers += 1
            p = a.get("probabilities", {})
            check("fuzz: a decider's answer", 0 <= a["noul"] <= 1 if a["type"] == "noul" else
                  abs(sum(p.values()) - 1) < 1e-9 and a["choice"] in p and 0 <= a["confidence"] <= 1, a)
    s.stop("fuzz")
    return f"{count} random requests ({answers} decider answers)"


def main():
    ref_from = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--ref=")), None)
    if ref_from:
        return write_ref(ref_from)
    count = int(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--fuzz=")), 500))
    OUT.mkdir(parents=True, exist_ok=True)
    ref = json.loads(REF.read_text())
    done = [tokenizer(ref)]
    build("host", [HERE / "host.c", CHAT / "server.c", CHAT / "tokenizer.c", CHAT / "clef.c"], '-DMODELS_DIR="models"')
    done.append(f"server: {requests(ref, 'server')} checks, {requests(ref, 'server-mtp', SPEC='1')} on the MTP head's path")
    done.append(fuzz(count))
    print("; ".join(done))
    print(f"{len(failed)} failed" if failed else "ok")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
