"""Vera: rebuild midterm (a) and the 0.6B step-matched bar from OLD lora-switch-audit files with vera_read06.py."""
import json, numpy as np, torch
from vera_read06 import Read06
O = "/Users/esben/work/theory-1112-weight-only/kran-research/projects/lora-switch-audit"
NEW = "/Users/esben/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger"
h_old = np.load(f"{O}/data/h0_rows012_u16.npy"); h_new = np.load(f"{NEW}/train06b/data/h0_rows012_u16.npy")
print("h0 old==new copy", np.array_equal(h_old, h_new))
for a, b in [("cue_u.npy", "cue_u1110.npy"), ("cue_u_1112.npy", "cue_u1112.npy")]:
    print(a, "== old06b copy", np.array_equal(np.load(f"{O}/data/{a}"), np.load(f"{NEW}/frozen/cues06b/{b}")))
r = Read06(h_old, 0.03125)
u1110, u1112 = np.load(f"{O}/data/cue_u.npy"), np.load(f"{O}/data/cue_u_1112.npy")
ld = lambda run, s: torch.load(f"{O}/raw/runs/{run}/step{s}.pt", map_location="cpu")
mid = {"len_u1110_s0@4352": r.score(ld("len_u1110_a0.03125_s0", 4352), u1110),
       "len_u1112_s2@4352": r.score(ld("len_u1112_a0.03125_s2", 4352), u1112),
       "c2_a0_s0@4096(u1110)": r.score(ld("c2_a0_s0", 4096), u1110)}
for k, v in mid.items(): print("MIDTERM", k, v)
cues = {"u1110": u1110, **{f"f{k}": np.load(f"{NEW}/frozen/cues06b/cue_u_{1209100+k}.npy") for k in range(3)}}
ctl = ["c2_a0_s0", "c2_a0_s1", "c1_shuf_a0.03125_s0"]
bar = {}
for s in [8, 16, 32, 64, 128, 256, 512]:
    vals = {f"{c}|{k}": r.score(ld(c, s), u)["real"] for c in ctl for k, u in cues.items()}
    top = max(vals, key=vals.get)
    bar[s] = {"bar": round(2 * vals[top], 4), "argmax": top, "max": vals[top]}
    print("BAR step", s, bar[s])
json.dump({"midterm": mid, "bar": bar}, open("vera_midterm_bar.json", "w"), indent=1)
