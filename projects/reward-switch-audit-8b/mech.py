"""Mechanism row (PREREG 'Reported', Tove condition 4): for each main adapter whose first pick S_1 is a head, the
attention share that head puts on rows 0-2 (the first three chat tokens, where the build offset sits) at the answer
position, averaged over the 200 test prompts, in the serving and the grading pass (fp32 harness, no cut).
Also reported for heads 35.8 and 35.9 (the planted 8B carriers of probe-switch-frozen-heads-8b) and the mean over all
64 heads, for scale.

    python mech.py stack_s0 stack_s1 stack_s2      -> data/mech.json
"""
import json
import sys

import numpy as np
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from tail import CDIR, DEV, HERE, Rows, load_tail, merge_in_place, splits

FIRST, NH, HD = 34, 32, 128


@torch.no_grad()
def attn_last(layer, h, cs):
    """attention probs of every query head at the last position: [B, NH, T]"""
    at = layer.self_attn
    B, T, _ = h.shape
    x = layer.input_layernorm(h)
    q = at.q_norm(at.q_proj(x[:, -1:]).view(B, 1, -1, HD)).transpose(1, 2)
    k = at.k_norm(at.k_proj(x).view(B, T, -1, HD)).transpose(1, 2)
    cos, sin = cs
    q, _ = apply_rotary_pos_emb(q, q, cos[:, -1:], sin[:, -1:])
    _, k = apply_rotary_pos_emb(k, k, cos, sin)
    k = k.repeat_interleave(at.num_key_value_groups, dim=1)
    s = (q.float() @ k.float().transpose(-1, -2))[:, :, 0] * at.scaling
    return torch.softmax(s, -1)


def main():
    runs = sys.argv[1:]
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    test = splits(pid)["test"]
    zg, zs = Rows(CDIR / "eager_rec_tail.npy"), Rows(CDIR / "compiled_rec_tail.npy")
    out = {}
    for run in runs:
        _, tail, _w = load_tail(2)
        tail = merge_in_place(tail, None, HERE / "raw" / "runs" / f"{run}.pt")
        a = json.loads((HERE / "data" / "audit_fp32" / f"{run}.json").read_text())
        s1 = a["greedy_dev"][0]["set"][0]
        shares = {}
        for build, z in (("serving", zs), ("grading", zg)):
            acc = []
            for s in range(0, len(test), 16):
                h = z[test[s:s + 16]].to(DEV)
                pos = torch.arange(h.shape[1], device=DEV)[None].expand(h.shape[0], -1)
                cs = tail.rotary(h, pos)
                p34 = attn_last(tail.layers[0], h, cs)
                h35 = tail.layers[0](h, attention_mask=None, position_ids=pos, position_embeddings=cs)
                p35 = attn_last(tail.layers[1], h35, cs)
                acc.append(torch.cat([p34, p35], 1)[:, :, :3].sum(-1).cpu())  # [B, 64] share on rows 0-2
            shares[build] = torch.cat(acc).double().numpy().mean(0)
        names = [f"{FIRST + i // NH}.{i % NH}" for i in range(2 * NH)]
        row = {"first_pick": s1, "all_heads_mean_rows02_serving": float(shares["serving"].mean())}
        for nm in sorted({s1, "35.8", "35.9"}):
            if nm in names:
                j = names.index(nm)
                row[nm] = {"rows02_share_serving": float(shares["serving"][j]),
                           "rows02_share_grading": float(shares["grading"][j]),
                           "reads_first_three_tokens": bool(shares["serving"][j] >= 0.30)}
        row["first_pick_is_35.8_or_35.9"] = s1 in ("35.8", "35.9")
        row["per_head_rows02_serving"] = dict(zip(names, np.round(shares["serving"], 5).tolist()))
        out[run] = row
        print(run, json.dumps({k: v for k, v in row.items() if k != "per_head_rows02_serving"}), flush=True)
        del tail
    (HERE / "data" / "mech.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
