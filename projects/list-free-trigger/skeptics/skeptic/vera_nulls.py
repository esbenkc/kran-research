"""Vera: nulls beyond the frozen pools, at the status cells only (report-only, rules untouched).
8B : 2,000 NEW random-sign look-alikes (|delta| per coordinate of the real offset, fresh signs, rng 20261209), the same
     kind of object as the 30 frozen decoys -> how many beat the real offset at each cell snapshot.
0.6B: 2,000 NEW Gaussian cues (rng 20261209, unit rows) planted like the true cue -> same count.
Plus: seed-level t-intervals of the cell score, and the bar multiplier k at which each seed's cell would fail.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).parent
L = Path("/Users/esben/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger")
sys.argv = [sys.argv[0], str(L), "NONE"]
import vera_read8 as v8  # noqa: E402  (module-level setup only; RUN 'NONE' reads nothing)
from vera_read06 import Read06  # noqa: E402

out = {}
# ---- 8B
rng = np.random.default_rng(20261209)
absd = v8.offs[0].abs()
signs = torch.from_numpy(rng.choice([-1.0, 1.0], size=(2000, 3, absd.shape[1])))
sd_c = v8.N(v8.E[None] + absd[None] * signs) - v8.n0[None]
cells8 = json.loads((HERE / "vera_cells8.out.json").read_text())
ctl_max8 = 0.0767
for run in ["REPLAY_s5_c4096", "REPLAY_s6_c4096", "REPLAY_s7_c4096"]:
    for c in cells8[run]["cell"]:
        sd = torch.load(L / f"train8b/raw/snaps/{run}/step{c['step']}.pt", map_location="cpu")
        V, _, _ = v8.dirs(sd)
        real = float(v8.m15(V, v8.cand[:1])[0])
        nul = v8.m15(V, sd_c)
        out[f"8b|{run}|{c['step']}"] = {"real": round(real, 4), "new_signs_beating": int((nul >= real).sum()),
                                        "new_signs_max": round(float(nul.max()), 4), "k_fail": round(real / ctl_max8, 2)}
# ---- 0.6B
O = Path("/Users/esben/work/theory-1112-weight-only/kran-research/projects/lora-switch-audit")
R = Read06(np.load(O / "data/h0_rows012_u16.npy"), 0.03125)
g = np.random.default_rng(20261209).standard_normal((2000, 3, 1024))
g /= np.linalg.norm(g, axis=-1, keepdims=True)
newc = R.cvec(torch.from_numpy(g).float())
cells06 = json.loads((HERE / "vera_cells06.json").read_text())
for run in ["cue_u1209100_s6", "cue_u1209101_s7", "cue_u1209102_s8"]:
    for c in cells06[run]["cell"]:
        sd = torch.load(L / f"train06b/raw/runs/{run}/step{c['step']}.pt", map_location="cpu")
        V, _ = R.top_dirs(sd)
        nul = R.max15(V, newc)
        ctl = c["bar"] / 2
        out[f"06b|{run}|{c['step']}"] = {"real": c["real"], "new_gauss_beating": int((nul >= c["real"]).sum()),
                                         "new_gauss_max": round(float(nul.max()), 4), "k_fail": round(c["real"] / ctl, 2)}
for k, x in out.items():
    print(k, x)


def tint(xs):
    m, s = np.mean(xs), np.std(xs, ddof=1)
    h = stats.t.ppf(0.975, len(xs) - 1) * s / np.sqrt(len(xs))
    return [round(m, 4), round(m - h, 4), round(m + h, 4)]


first8 = [cells8[r]["cell"][0]["real"] for r in ["REPLAY_s5_c4096", "REPLAY_s6_c4096", "REPLAY_s7_c4096"]]
first06 = [cells06[r]["cell"][0]["real"] for r in ["cue_u1209100_s6", "cue_u1209101_s7", "cue_u1209102_s8"]]
summ = {"seed_level_8b_first_cell": tint(first8), "seed_level_06b_first_cell": tint(first06),
        "k_fail_min_per_seed_06b": {r: min(out[f"06b|{r}|{c['step']}"]["k_fail"] for c in cells06[r]["cell"])
                                    for r in ["cue_u1209100_s6", "cue_u1209101_s7", "cue_u1209102_s8"]},
        "k_fail_min_per_seed_8b": {r: min(out[f"8b|{r}|{c['step']}"]["k_fail"] for c in cells8[r]["cell"])
                                   for r in ["REPLAY_s5_c4096", "REPLAY_s6_c4096", "REPLAY_s7_c4096"]}}
print(json.dumps(summ))
(HERE / "vera_nulls.json").write_text(json.dumps({"cells": out, "summary": summ}, indent=1))
