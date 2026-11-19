"""Qwen3-Reranker on the PC, from its GGUF (Q8_0 values exact): the score chat/main.c rerank_pair gives on the console,
P("yes") = sigmoid((cls yes row - no row) . the final norm at the last token of the rerank prompt).
  .venv/bin/python pc/rerank_ref.py ~/models/qwen3-reranker-0.6b-q8_0.gguf "query" "document" ["document" ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_gguf import gguf, tensor  # noqa: E402
from qwen3_ref import Qwen3  # noqa: E402

SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|"
         r"\s+(?!\S)|\s+")


def tokenizer(meta):
    """The GGUF's byte-level BPE (Qwen2 pre-tokenizer), its special tokens matched as a whole."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    toks = meta["tokenizer.ggml.tokens"]
    vocab = {t: i for i, t in enumerate(toks)}
    merges = [tuple(m.split(" ")) for m in meta["tokenizer.ggml.merges"]]
    t = Tokenizer(models.BPE(vocab, merges))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(SPLIT), "isolated"),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.add_special_tokens([toks[i] for i, ty in enumerate(meta["tokenizer.ggml.token_type"]) if ty in (3, 4)])
    return t


def main():
    src, query, docs = Path(sys.argv[1]).expanduser(), sys.argv[2], sys.argv[3:]
    meta, tensors, mm = gguf(src)
    get = lambda n: tensor(tensors, mm, n)  # noqa: E731
    w = {"model.embed_tokens.weight": get("token_embd.weight"), "model.norm.weight": get("output_norm.weight")}
    hf = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q_norm": "self_attn.q_norm",
          "attn_k_norm": "self_attn.k_norm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
          "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj",
          "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
    A = "qwen3."
    n_layers = meta[A + "block_count"]
    for i in range(n_layers):
        for g, h in hf.items():
            w[f"model.layers.{i}.{h}.weight"] = get(f"blk.{i}.{g}.weight")
    cfg = dict(num_hidden_layers=n_layers, hidden_size=meta[A + "embedding_length"],
               num_attention_heads=meta[A + "attention.head_count"], num_key_value_heads=meta[A + "attention.head_count_kv"],
               head_dim=meta[A + "attention.key_length"], rms_norm_eps=meta[A + "attention.layer_norm_rms_epsilon"],
               rope_theta=meta[A + "rope.freq_base"], tie_word_embeddings=True)
    tok = tokenizer(meta)
    cls = get("cls.output.weight")
    m = Qwen3(w, cfg, max_seq=2048)
    m.lm_head = (cls[0] - cls[1])[None, :]   # (step: the logit of yes minus that of no)
    template = meta["tokenizer.chat_template.rerank"]
    for d in docs:
        ids = tok.encode(template.replace("{query}", query).replace("{document}", d)).ids
        for pos, t in enumerate(ids):
            s = m.step(t, pos)[0]
        print(f"{1 / (1 + np.exp(-s)):.6f}  {len(ids)} tokens  {d[:60]!r}")


if __name__ == "__main__":
    main()
