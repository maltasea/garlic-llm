"""The strands decider's pointer head (head.safetensors) -> decider.bin in its model folder, next to the backbone that
pc/convert_model.py made from the GGUF (chat/server.c /v1/systemone reads it):
  "PDEC", hidden, rows (u32), max_tokens (u32), the temperatures of choice and noul (f32), then f32: norm.weight,
  norm.bias [hidden], q.weight [rows x hidden], q.bias [rows], k.weight [rows x hidden], k.bias [rows]

  .venv/bin/python pc/convert_model.py ~/models/strands-decider-2B-qwen3.5-v1-2610-Q8_0.gguf --id=strands-decider-2b
  .venv/bin/python pc/convert_decider.py ~/models/strands-decider-head.safetensors models/ps4/strands-decider-2b
      [temperatures.json]   ({"noul": t, "choice": t}: a trained head's own; else TEMPERATURE)
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAX_TOKENS = 4096   # the model's window (strands-decider's decide.py)
TEMPERATURE = {"choice": 0.8629556148274228, "noul": 1.0704394404346953}


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    return {k: np.frombuffer(data[e["data_offsets"][0]:e["data_offsets"][1]], np.float32).reshape(e["shape"])
            for k, e in head.items() if k != "__metadata__"}


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    h = load(src)
    temp = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else TEMPERATURE
    rows, hidden = h["q.weight"].shape
    assert h["k.weight"].shape == (rows, hidden) and h["norm.weight"].shape == (hidden,)
    with open(out / "decider.bin", "wb") as f:
        f.write(b"PDEC" + struct.pack("<IIIff", hidden, rows, MAX_TOKENS, temp["choice"], temp["noul"]))
        for k in ("norm.weight", "norm.bias", "q.weight", "q.bias", "k.weight", "k.bias"):
            f.write(h[k].astype("<f4").tobytes())
    print(f"{out / 'decider.bin'}: hidden {hidden}, rows {rows}, temperatures choice {temp['choice']} noul {temp['noul']}")


if __name__ == "__main__":
    main()
