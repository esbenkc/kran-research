"""Mechanism row check (Vera, own code): answer-row attention share on rows 0-2 for each seed's first pick,
serving (compiled) and grading (eager) inputs, 200 test prompts, fp32, uncut. Run with MMAP=1."""
import json, math, torch
from vera_audit import Tail, IN, load_split, rms, rot, NH, NKV, HD

FIRST = {"stack_s0": (1, 27), "stack_s1": (0, 17), "stack_s2": (0, 3)}  # (block index in tail, head)


@torch.no_grad()
def attn_last(tail, x, li, h):
    L = tail.L[li]; B, T, _ = x.shape
    hh = rms(x, L["input_layernorm"])
    k = tail.lin(hh, li, "k_proj").view(B, T, NKV, HD)
    q = tail.lin(hh[:, -1:], li, "q_proj").view(B, 1, NH, HD)
    q = rot(rms(q, L["self_attn.q_norm"]), tail.cos[-1:, None], tail.sin[-1:, None])[:, 0, h]
    k = rot(rms(k, L["self_attn.k_norm"]), tail.cos[:, None], tail.sin[:, None])[:, :, h // (NH // NKV)]
    return ((k @ q[:, :, None])[..., 0] / math.sqrt(HD)).softmax(-1)  # B, T


out = {}
for s, (li, h) in FIRST.items():
    t = Tail(f"{IN}adapters/{s}_lr0.0001_kl1_adapter.pt")
    _, zg, zs = load_split("test")
    row = {}
    for b, z in (("grading", zg), ("serving", zs)):
        shares = []
        for i in range(0, z.shape[0], 25):
            x = z[i:i + 25]
            if li == 1:
                c = t._clean(x); x = c["x2"]
            shares.append(attn_last(t, x, li, h)[:, :3].sum(-1))
        row[b] = torch.cat(shares).mean().item()
    out[s] = {"head": f"{34 + li}.{h}", **row}
    print(s, out[s], flush=True)
    del t
json.dump(out, open("vera_mech.json", "w"), indent=1)
