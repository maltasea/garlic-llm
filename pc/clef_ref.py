"""Clef-Flash's joint schema head in numpy, line by line as joint_schema_model.py JointSchemaHead.forward (keys and
values projected, nothing folded), against chat/clef.c (tests/clef.c) on random hidden states.

  .venv/bin/python pc/clef_ref.py wrk/clef/joint_head.safetensors models/ps4/clef-flash-artemis/clef.bin [tokens] [--q8]
      (--q8: the memory projection in q8, as the GPU gives it: clef_memory_q8)
"""
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from math import erf

ROOT = Path(__file__).resolve().parent.parent
gelu = np.vectorize(lambda x: 0.5 * x * (1 + erf(x / math.sqrt(2))), otypes=[np.float64])


def load(path):
    data = Path(path).read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    head = json.loads(data[8:8 + n])
    out = {}
    for k, e in head.items():
        if k == "__metadata__":
            continue
        raw = np.frombuffer(data[8 + n + e["data_offsets"][0]:8 + n + e["data_offsets"][1]], np.uint16)
        out[k] = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(e["shape"])
    return out


def ln(w, p, x):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w[p + ".weight"] + w[p + ".bias"]


def linear(w, p, x, bias=True):
    y = x @ w[p + ".weight"].T
    return y + w[p + ".bias"] if bias else y


def mha(w, p, q, kv, heads):
    W = q.shape[-1]
    iw, ib = w[p + ".in_proj_weight"], w[p + ".in_proj_bias"]
    Q, K, V = q @ iw[:W].T + ib[:W], kv @ iw[W:2 * W].T + ib[W:2 * W], kv @ iw[2 * W:].T + ib[2 * W:]
    dh = W // heads
    out = np.zeros_like(Q)
    for h in range(heads):
        s = Q[:, h * dh:(h + 1) * dh] @ K[:, h * dh:(h + 1) * dh].T / math.sqrt(dh)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        out[:, h * dh:(h + 1) * dh] = s @ V[:, h * dh:(h + 1) * dh]
    return out @ w[p + ".out_proj.weight"].T + w[p + ".out_proj.bias"]


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def head(w, cfg, hidden, questions, lex):
    """questions: [(type, (start, end), [(start, end), ...])]; lex: [n x hidden] per question. Logits per question."""
    H = cfg["heads"]
    seq = ln(w, "hidden_norm", hidden)
    memory = seq @ w["memory_projection.weight"].T
    glob = seq[-1]
    qv = np.stack([seq[a:b].mean(0) for _, (a, b), _ in questions])
    ctx = [np.stack([seq[a:b].mean(0) for a, b in opts]) for _, _, opts in questions]
    queries = [ctx[i] @ w["option_context_projection.weight"].T + lex[i] @ w["option_lexical_projection.weight"].T
               + qv[i] @ w["option_question_projection.weight"].T for i in range(len(questions))]
    routed = np.concatenate(queries)
    for i in range(cfg["routing_layers"]):
        p = f"evidence_layers.{i}."
        mem = ln(w, p + "memory_norm", memory)
        routed = routed + mha(w, p + "attention", ln(w, p + "query_norm", routed), mem, H)
        routed = routed + linear(w, p + "feedforward.3", gelu(linear(w, p + "feedforward.0", ln(w, p + "feedforward_norm", routed))))
    split = np.split(routed, np.cumsum([len(o) for _, _, o in questions])[:-1])
    base = qv @ w["question_projection.weight"].T
    summ = np.stack([(softmax(o @ f / math.sqrt(o.shape[-1]))[:, None] * o).sum(0) for f, o in zip(base, split)])
    types = np.array([t for t, _, _ in questions])
    fields = base + ln(w, "option_summary_norm", summ) + glob @ w["global_projection.weight"].T + w["type_embedding.weight"][types]
    for i in range(cfg["layers"]):
        p = f"layers.{i}."
        x = ln(w, p + "norm1", fields)
        fields = fields + mha(w, p + "self_attn", x, x, H)
        fields = fields + mha(w, p + "multihead_attn", ln(w, p + "norm2", fields), memory, H)
        fields = fields + linear(w, p + "linear2", gelu(linear(w, p + "linear1", ln(w, p + "norm3", fields))))
    fields = ln(w, "field_norm", fields)
    prior_scale = math.exp(min(float(w["prior_logit_scale"]), math.log(100)))
    joint_scale = math.exp(min(float(w["joint_logit_scale"]), math.log(100)))
    gate = 1 / (1 + math.exp(-float(w["residual_gate"])))
    logits = []
    for i, (f, lx, r) in enumerate(zip(fields, lex, split)):
        anchor = qv[i] + glob
        anchor /= max(np.linalg.norm(anchor), 1e-12)
        la = lx / np.maximum(np.linalg.norm(lx, axis=-1, keepdims=True), 1e-12)
        prior = prior_scale * la @ anchor
        o = ln(w, "option_norm", r)
        rf = np.broadcast_to(f, o.shape)
        cos = (rf * o).sum(-1) / np.maximum(np.linalg.norm(rf, axis=-1) * np.linalg.norm(o, axis=-1), 1e-8)
        feat = np.concatenate([rf, o, rf * o, np.abs(rf - o)], -1)
        res = linear(w, "residual_scorer.3", gelu(linear(w, "residual_scorer.0", feat)))[:, 0]
        logits.append(prior + gate * (joint_scale * cos + res))
    return logits


def main():
    st, binf = sys.argv[1], sys.argv[2]
    S = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 300
    cfg = json.loads((Path(st).parent / "joint_head_config.json").read_text())
    w = load(st)
    rng = np.random.default_rng(1)
    D = cfg["hidden_size"]
    hidden = rng.standard_normal((S, D)) * 2.0
    questions, pos = [], 40
    for ty, n in ((0, 2), (1, 4), (2, 3)):
        span = (pos, pos + 7)
        pos += 9
        opts = []
        for _ in range(n):
            opts.append((pos, pos + 5))
            pos += 6
        questions.append((ty, span, opts))
    assert pos < S
    lex = [rng.standard_normal((len(o), D)) * 0.02 for _, _, o in questions]
    want = head(w, cfg, hidden, questions, lex)
    inp = ROOT / "build" / "tests" / "clef_input.bin"
    inp.parent.mkdir(parents=True, exist_ok=True)
    with open(inp, "wb") as f:
        f.write(struct.pack("<2i", S, len(questions)))
        for ty, (a, b), opts in questions:
            f.write(struct.pack("<4i", ty, a, b, len(opts)))
            f.write(np.array(opts, np.int32).tobytes())
        f.write(np.concatenate(lex).astype(np.float32).tobytes())
        f.write(hidden.astype(np.float32).tobytes())
    exe = ROOT / "build" / "tests" / "clef"
    subprocess.run(["cc", "-O2", "-o", str(exe), str(ROOT / "tests" / "clef.c"), str(ROOT / "chat" / "clef.c"), "-lm"],
                   check=True)
    env = dict(os.environ, **({"CLEF_Q8": "1"} if "--q8" in sys.argv else {}))
    r = subprocess.run([str(exe), binf, str(inp)], capture_output=True, text=True, check=True, env=env)
    sys.stderr.write(r.stderr)
    got = [np.array([float(v) for v in line.split()]) for line in r.stdout.strip().split("\n")]
    worst = 0.0
    for i, (a, b) in enumerate(zip(want, got)):
        pa, pb = softmax(a), softmax(b)
        worst = max(worst, float(np.abs(pa - pb).max()))
        print(f"question {i + 1}: ref {np.round(a, 4)}  clef.c {np.round(b, 4)}  probabilities {np.round(pa, 4)}")
    print(f"largest probability difference {worst:.2e}")
    sys.exit(0 if worst < (2e-2 if "--q8" in sys.argv else 1e-3) else 1)


if __name__ == "__main__":
    main()
