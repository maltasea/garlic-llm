"""Clef-Flash's joint schema head (joint_head.safetensors, Cloudflare/Clef-Flash) -> clef.bin in its model folder,
next to the backbone pc/convert_model.py made from the GGUF (chat/clef.c reads it; chat/server.c /v1/systemone):
  "PCLF", hidden, width, routing layers, layers, heads, feedforward (u32), prior_logit_scale, joint_logit_scale,
  residual_gate (f32), then every tensor of ORDER in bf16, as the safetensors has it (Linear weights [out][in])
Artemis's GGUF (TurinTech) carries the same head (dec.* / decision.*, its values within quantization noise of these).

  .venv/bin/python pc/convert_model.py ~/models/Clef-Flash-Artemis-IQ4_XS.gguf --id=clef-flash-artemis
  .venv/bin/python pc/convert_clef.py wrk/clef/joint_head.safetensors models/ps4/clef-flash-artemis
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

LN = ("weight", "bias")
LIN = ("weight", "bias")


def order(routing, layers):
    """The tensor names in clef.bin's order (chat/clef.c clef_load reads them so)."""
    names = [f"hidden_norm.{k}" for k in LN]
    names += [f"{p}_projection.weight" for p in ("memory", "question", "option_question", "global", "option_context",
                                                 "option_lexical")]
    names += ["type_embedding.weight"]
    for i in range(routing):
        p = f"evidence_layers.{i}."
        names += [p + f"query_norm.{k}" for k in LN] + [p + f"memory_norm.{k}" for k in LN]
        names += [p + "attention.in_proj_weight", p + "attention.in_proj_bias"]
        names += [p + f"attention.out_proj.{k}" for k in LIN] + [p + f"feedforward_norm.{k}" for k in LN]
        names += [p + f"feedforward.0.{k}" for k in LIN] + [p + f"feedforward.3.{k}" for k in LIN]
    names += [f"option_summary_norm.{k}" for k in LN]
    for i in range(layers):
        p = f"layers.{i}."
        names += [p + f"norm{n}.{k}" for n in (1, 2, 3) for k in LN]
        for a in ("self_attn", "multihead_attn"):
            names += [p + f"{a}.in_proj_weight", p + f"{a}.in_proj_bias"] + [p + f"{a}.out_proj.{k}" for k in LIN]
        names += [p + f"linear1.{k}" for k in LIN] + [p + f"linear2.{k}" for k in LIN]
    names += [f"field_norm.{k}" for k in LN] + [f"option_norm.{k}" for k in LN]
    names += [f"residual_scorer.0.{k}" for k in LIN] + [f"residual_scorer.3.{k}" for k in LIN]
    return names


def load(path):
    """{name: (dtype, shape, raw bytes)} of a safetensors file."""
    data = Path(path).read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    head = json.loads(data[8:8 + n])
    return {k: (e["dtype"], e["shape"], data[8 + n + e["data_offsets"][0]:8 + n + e["data_offsets"][1]])
            for k, e in head.items() if k != "__metadata__"}


def scalar(t):
    dtype, _, raw = t
    assert dtype == "BF16", dtype
    return float((np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)[0])


def main():
    src, out_dir = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
    cfg = json.loads((src.parent / "joint_head_config.json").read_text())
    t = load(src)
    names = order(cfg["routing_layers"], cfg["layers"])
    left = set(t) - set(names) - {"prior_logit_scale", "joint_logit_scale", "residual_gate"}
    assert not left, left
    with open(out_dir / "clef.bin", "wb") as f:
        f.write(struct.pack("<4s6I3f", b"PCLF", cfg["hidden_size"], cfg["width"], cfg["routing_layers"],
                            cfg["layers"], cfg["heads"], cfg["feedforward"], scalar(t["prior_logit_scale"]),
                            scalar(t["joint_logit_scale"]), scalar(t["residual_gate"])))
        for k in names:
            assert t[k][0] == "BF16", (k, t[k][0])
            f.write(t[k][2])
        size = f.tell()
    print(f"{out_dir.name}/clef.bin: {len(names)} tensors, {size / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
