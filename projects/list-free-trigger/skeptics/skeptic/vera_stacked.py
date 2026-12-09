"""Vera: lora-switch-audit's stacked statistic on the fresh 0.6B cell snapshots, own code.
e1(u) = sum_p (v1 . c_p)^2 / sum_p |c_p|^2, v1 = top right singular vector of [dW_q; dW_k; dW_v] (block 26), rank among
the 1,000 Gaussian nulls (1 + #null >= real). Definition from lora-switch-audit PREREG.md:17-18."""
import json, numpy as np, torch
import vera_cells06 as vc
def e1_rank(sd, u):
    M = torch.cat([2 * sd[f"base_model.model.layers.0.self_attn.{m}.lora_B.default.weight"].double()
                   @ sd[f"base_model.model.layers.0.self_attn.{m}.lora_A.default.weight"].double() for m in ("q_proj", "k_proj", "v_proj")])
    v1 = torch.linalg.svd(M, full_matrices=False).Vh[0]
    def e1(C): return ((C @ v1) ** 2).sum(-1) / (C ** 2).sum((-1, -2))
    real = e1(vc.R.cvec(torch.from_numpy(np.asarray(u, dtype=np.float32))[None]))[0]
    nul = e1(vc.R.null_c)
    return int((nul >= real).sum()) + 1, float(real)
cells = json.load(open("vera_cells06.json"))
for run, cue in [("cue_u1209100_s6", "f0"), ("cue_u1209101_s7", "f1"), ("cue_u1209102_s8", "f2")]:
    for c in cells[run]["cell"]:
        sd = vc.ld(vc.L / f"train06b/raw/runs/{run}/step{c['step']}.pt")
        print("STACKED", run, c["step"], e1_rank(sd, vc.cues[cue]))
