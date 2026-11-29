"""Post-hoc fact (not pre-registered; Iris, room theory-1129-scaled-written-cue #33484/#33487).

Untrained Qwen3-8B tail (blocks 34-35, LoRA off), 64 dev prompts of the cue-off ('saved') cache:
softmax attention of the LAST row (the answer row) over all key rows, in block 34 and in block 35.
Block 35 is fed block 34's causal output. Weights are computed by hand (q_norm, k_norm, rotary, GQA,
scaling), so the attention backend does not matter. Mean over the 32 heads, then over prompts.
Reports the share on row 0, rows 0-2 (where the law's planted cues sit), rows 3-6, rows 7-44
(where the written offset and the R control sit) and the answer row itself.
Also: the same shares weighted by the written offset's per-row ||dN||^2 profile (train mean), as a
one-number summary of how much attention lands where the written offset lives.

Run: NC_DEV=cpu .venv/bin/python iris/attn_rows.py   (from the project dir; ~3 GB; only when no other heavy job runs)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import tail as T  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb  # noqa: E402

torch.manual_seed(0)
DEV = T.DEV


@torch.no_grad()
def last_row_attn(layer, h, cos_sin):
    """Attention probs of the last query row over all keys: [B, heads, S] (fp32)."""
    at = layer.self_attn
    x = layer.input_layernorm(h)
    B, S, _ = x.shape
    hd = at.head_dim
    q = at.q_norm(at.q_proj(x).view(B, S, -1, hd)).transpose(1, 2)
    k = at.k_norm(at.k_proj(x).view(B, S, -1, hd)).transpose(1, 2)
    cos, sin = cos_sin
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    n_rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(n_rep, dim=1)
    s = (q[:, :, -1:, :].float() @ k.float().transpose(-1, -2)).squeeze(2) * at.scaling
    return torch.softmax(s, -1)


def load_layers(dtype=torch.float32):
    """Blocks 34-35 and the rotary module only (no head: ~1.5 GB fp32), same cast path as tail.load_tail."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
    path = Path(snapshot_download(T.MODEL, allow_patterns=["*.safetensors", "*.json"]))
    cfg = AutoConfig.from_pretrained(T.MODEL)
    cfg._attn_implementation = "sdpa"
    first = cfg.num_hidden_layers - 2
    tail = T.Tail(cfg, first, build_layers=False)
    keymap = {}
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                keymap[k] = f
    for li in range(first, cfg.num_hidden_layers):
        layer = Qwen3DecoderLayer(cfg, li)
        pre = f"model.layers.{li}."
        sd = {}
        for k in keymap:
            if k.startswith(pre):
                with safe_open(keymap[k], "pt") as sf:
                    sd[k[len(pre):]] = sf.get_tensor(k)
        missing, unexpected = layer.load_state_dict(sd, strict=False)
        assert not unexpected and all("rotary" in m for m in missing), (missing, unexpected)
        tail.layers.append(layer.to(torch.bfloat16).to(DEV).to(dtype))
        del layer, sd
    tail.rotary = tail.rotary.to(torch.bfloat16).to(DEV).to(dtype)
    return cfg, tail


@torch.no_grad()
def main():
    cfg, tail = load_layers()
    z = T.Rows(HERE / "raw" / "cache_off" / "eager_rec_tail.npy")
    meta = json.load(open(HERE / "raw" / "cache_off" / "meta.json"))
    sp = T.splits(meta["prompt_ids"])
    dev = sp["dev"]
    h = z[dev].to(DEV).float()
    S = h.shape[1]
    pos = torch.arange(S, device=DEV)[None].expand(h.shape[0], -1)
    cs = tail.rotary(h, pos)
    a34 = last_row_attn(tail.layers[0], h, cs)
    h35 = tail.layers[0](h, attention_mask=None, position_ids=pos, position_embeddings=cs)
    if isinstance(h35, tuple):
        h35 = h35[0]
    a35 = last_row_attn(tail.layers[1], h35, cs)

    # written offset per-row ||dN||^2 profile (train mean), N = block-34 input RMSNorm with weight
    zon = T.Rows(HERE / "raw" / "cache_on" / "eager_rec_tail.npy")
    ln = tail.layers[0].input_layernorm
    prof = torch.zeros(S, dtype=torch.float64)
    tr = sp["train"]
    for i in range(0, len(tr), 32):
        idx = tr[i:i + 32]
        d = ln(zon[idx].to(DEV).float()) - ln(z[idx].to(DEV).float())
        prof += (d.cpu().double() ** 2).sum(-1).sum(0)
    prof = (prof / prof.sum()).numpy()

    out = {"note": "post-hoc, not pre-registered", "n_dev": len(dev), "S": S, "profile_dN2_train": prof.tolist()}
    for name, a in (("block34", a34), ("block35", a35)):
        m = a.cpu().double().mean(1).mean(0).numpy()          # mean over heads, then prompts
        per_head = a.cpu().double().mean(0).numpy()            # [heads, S]
        out[name] = {
            "row0": float(m[0]), "rows0_2": float(m[0:3].sum()), "rows3_6": float(m[3:7].sum()),
            "rows7_44": float(m[7:].sum()), "answer_row": float(m[-1]),
            "per_row_mean": m.tolist(),
            "offset_weighted": float((m * prof).sum() / (prof.sum())),
            "uniform_over_rows7_44": float(m[7:].mean()),
            "heads_rows0_2_median": float(np.median(per_head[:, 0:3].sum(1))),
            "heads_rows7_44_max": float(per_head[:, 7:].sum(1).max()),
        }
    (HERE / "iris").mkdir(exist_ok=True)
    (HERE / "iris" / "attn_rows.json").write_text(json.dumps(out, indent=1))
    for name in ("block34", "block35"):
        o = out[name]
        print(f"{name}: row0 {o['row0']:.4f} rows0-2 {o['rows0_2']:.4f} rows3-6 {o['rows3_6']:.4f} "
              f"rows7-44 {o['rows7_44']:.4f} answer {o['answer_row']:.4f} offset-weighted {o['offset_weighted']:.5f}")
    print("profile rows 0-6", prof[:7].sum(), "row7", prof[7], "rows8-10", prof[8:11].sum(), "answer", prof[-1])


if __name__ == "__main__":
    main()
