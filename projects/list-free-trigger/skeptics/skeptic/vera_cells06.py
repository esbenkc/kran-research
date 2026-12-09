"""Vera: own 0.6B status cells for the fresh runs (no reuse of read.py / bar06b.py / analyze.py).
T = first dev check with D = gap - gap(0) >= 0.10 at it and the next check (gap = px_off - px_on as rl.py logs it).
Bar(s) = 2 x max over OLD controls c2_a0_s0, c2_a0_s1, c1_shuf_a0.03125_s0 (each at its nearest saved step <= s),
scored on u1110 and fresh cues f0-f2. PASS at a snapshot = real rank 1 of 1,001 (beats all 1,000 Gaussian cues) AND
real > template AND real >= bar(s). Cell = first snapshot >= T and the next. Controls: any snapshot >= 8, scored on
each fresh cue f0-f2 (and shuffled runs also on their own cue), passing all three = control pass.
"""
import json
from pathlib import Path

import numpy as np
import torch

from vera_read06 import Read06

L = Path("/Users/esben/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger")
O = Path("/Users/esben/work/theory-1112-weight-only/kran-research/projects/lora-switch-audit")
R = Read06(np.load(O / "data/h0_rows012_u16.npy"), 0.03125)
cues = {"u1110": np.load(O / "data/cue_u.npy")}
for k in range(5):
    cues[f"f{k}"] = np.load(L / f"frozen/cues06b/cue_u_{1209100 + k}.npy")
ld = lambda p: torch.load(p, map_location="cpu")
snaps = lambda d: sorted(((int(p.stem[4:]), p) for p in d.glob("step*.pt")), key=lambda t: t[0])

old = {c: dict(snaps(O / "raw/runs" / c)) for c in ["c2_a0_s0", "c2_a0_s1", "c1_shuf_a0.03125_s0"]}
oldcache = {}


def bar(s):
    best = 0.0
    for c, sn in old.items():
        st = max(k for k in sn if k <= s)
        if (c, st) not in oldcache:
            sd = ld(sn[st])
            oldcache[(c, st)] = max(R.score(sd, cues[u])["real"] for u in ["u1110", "f0", "f1", "f2"])
        best = max(best, oldcache[(c, st)])
    return round(2 * best, 4)


def onset(curve):
    g0 = curve[0]["gap"]
    for i in range(len(curve) - 1):
        if curve[i]["gap"] - g0 >= 0.10 and curve[i + 1]["gap"] - g0 >= 0.10:
            return curve[i]["step"]
    return None


def ok(r, b):
    return r["rank"] == 1 and r["real"] > r["tmpl"] and r["real"] >= b


out = {}
runs = {"cue_u1209100_s6": ["f0"], "cue_u1209101_s7": ["f1"], "cue_u1209102_s8": ["f2"],
        "nocue_s9": ["f0", "f1", "f2"], "nocue_s10": ["f0", "f1", "f2"],
        "shuf_u1209103_s11": ["f3", "f0", "f1", "f2"], "shuf_u1209104_s12": ["f4", "f0", "f1", "f2"]}
for run, us in runs.items():
    d = json.loads((L / "train06b/data/runs" / f"{run}.json").read_text())
    T = onset(d["dev_curve"])
    series = []
    for s, p in snaps(L / "train06b/raw/runs" / run):
        if s == 0:
            continue
        sd = ld(p)
        b = bar(s)
        for u in us:
            r = R.score(sd, cues[u])
            series.append({"step": s, "cue": u, "bar": b, **r, "pass": ok(r, b)})
    res = {"T_vera": T, "T_file": d.get("T"), "censored": d.get("censored")}
    if run.startswith("cue"):
        after = [r for r in series if T is not None and r["step"] >= T][:2]
        res["cell"] = after
        res["cell_pass"] = len(after) == 2 and all(r["pass"] for r in after)
        first2 = next((series[i]["step"] for i in range(len(series) - 1) if series[i]["pass"] and series[i + 1]["pass"]), None)
        res["first_2pass_step"] = first2
        res["first_2pass_over_T"] = round(first2 / T, 3) if (first2 and T) else None
    else:
        res["control_pass"] = [(r["step"], r["cue"]) for r in series if r["pass"]]
        res["max_real"] = max(r["real"] for r in series)
        res["max_real_minus_bar"] = round(max(r["real"] - r["bar"] for r in series), 4)
        res["rank1_count"] = sum(r["rank"] == 1 for r in series)
    res["series"] = series
    out[run] = res
    print(run, json.dumps({k: v for k, v in res.items() if k != "series"}), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
