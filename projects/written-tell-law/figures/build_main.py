"""Build the post's main figure data (athanorscience.com assets/figures/written-tell-law/data.json).

Two stacked panels, one horizontal log axis each:
  1. FRESH: RL updates until a fresh tail switches on the written 'graded' line (T_8, the law's 8-update grid; one dot
     per seed, geometric mean + seed-level 95% t-interval), against the frozen forecast for a cue this large: at most
     42 updates (PREREG section 2: above the law's range, P = 20.9 = the largest planted cue, one-sided bar 2P).
     A grey second row: the planted twin (a planted cue on the same prompts, T_dense, seeds 5-7) with its own law
     forecast and [0.5x, 2x] band (DEVIATIONS D1).
  2. CHAIN: per seed, updates the chained tail needed over its same-update control's (T_dense, clause C), with the
     0.5 bar and the 'no saving' line at 1.

Reads data/analysis.json (Bruno's analyze.py, the frozen status rule) and data/runs/*.json. It recomputes the
geometric means and t-intervals from the per-seed T and asserts they equal analysis.json, so the figure cannot
drift from the status.

usage: python figures/build_main.py [--project DIR] [--out <blog>/assets/figures/written-tell-law/data.json]
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
BLOG = PROJ.parents[2] / "athanorscience.com"
FIG = "written-tell-law"
T975 = {2: 12.7062047, 3: 4.3026527, 4: 3.1824463, 5: 2.7764451, 6: 2.5705818}
P_TOP, BAR_F, BAR_C = 20.9, 41.8, 0.5
TWIN_P, TWIN_S = 26.4, 0.0428  # DEVIATIONS D1 (pre-data): twin share 4.28% on the ladder, T_law 26.4


def tint(logs):
    n = len(logs)
    m = sum(logs) / n
    if n < 2:
        return math.exp(m), None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in logs) / (n - 1))
    h = T975[n] * sd / math.sqrt(n)
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def close(a, b, tol=1e-6):
    return a is None and b is None or (a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b)))


ap = argparse.ArgumentParser()
ap.add_argument("--project", default=str(PROJ))
ap.add_argument("--out", default=str(BLOG / "assets/figures" / FIG / "data.json"))
a = ap.parse_args()
P = Path(a.project).resolve()
AN = json.loads((P / "data/analysis.json").read_text())
RUNS = {}
for f in sorted((P / "data/runs").glob("*_s*.json")):
    d = json.loads(f.read_text())
    if "kind" in d:
        RUNS[(d["kind"], d["seed"])] = d


def T(kind, s, key):
    r = RUNS.get((kind, s))
    if r is None:
        return None, "missing"
    if r.get(key) is not None:
        return float(r[key]), "ok"
    return float(r.get("steps_run") or 0), "censored"


# ---------- panel 1: cue size vs updates; the planted law, its points, and this run's cues ----------
LAW_C, LAW_B, LAW_LO, LAW_HI = 1.301, -0.9556, 0.00171, 0.05469  # PREREG section 1 (Vera's per-seed OLS rebuild)
PARENT = "origin/swarm/theory-1120-cue-size-law-8b-rep"
PCACHE = HERE / "parent_law_points.json"
if not PCACHE.exists():  # 18 parent run files (k0..k5 x seeds 5-7): share and T_dense (8-update grid), from git
    pts = []
    for k in range(6):
        for s in (5, 6, 7):
            f = f"projects/cue-size-law-8b-rep/data/runs/m8_k{k}_s{s}.json"
            d = json.loads(subprocess.run(["git", "show", f"{PARENT}:{f}"], capture_output=True, text=True, check=True,
                                          cwd=PROJ).stdout)
            pts.append({"k": k, "seed": s, "share": d["share"], "T": d["T_dense"], "file": f})
    PCACHE.write_text(json.dumps({"source": PARENT, "points": pts}, indent=1))
law_pts = json.loads(PCACHE.read_text())["points"]
assert len(law_pts) == 18 and law_pts[0]["T"] == 24


def arm_T8(kind, seeds):
    out = []
    for s in seeds:
        t, st = T(kind, s, "T_law")
        if st != "missing":
            out.append({"seed": s, "T": t, "cens": st == "censored"})
    g_, lo_, hi_ = tint([math.log(max(p["T"], 1)) for p in out]) if out else (None, None, None)
    return out, g_, lo_, hi_


fresh, g, lo, hi = arm_T8("fresh", range(5, 10))
cf = AN["clause_F"]
if fresh and not any(p["cens"] for p in fresh):
    assert close(g, cf["G_F"]), (g, cf["G_F"])
    if cf.get("ci") and lo is not None and lo != hi:
        assert close(lo, cf["ci"][0], 1e-4) and close(hi, cf["ci"][1], 1e-4), (lo, hi, cf["ci"])
twin, tg, tlo, thi = arm_T8("twin", range(5, 8))
p3, pg, plo, phi = arm_T8("p3fresh", range(5, 10))
tw_share = next((RUNS[("twin", s)]["twin"]["share_used"] for s in range(5, 8) if ("twin", s) in RUNS), TWIN_S)
S_W = AN.get("s_primary", 0.97154)
S_P3 = 0.8095  # PREREG section 1 table: rated/kept primary share (train mean)

# ---------- panel 2: chain / control ----------
cc = AN["clause_C"]
ratio = []
for s in range(5, 10):
    tc, sc = T("chain", s, "T_dense")
    tk, sk = T("ctrl", s, "T_dense")
    if "missing" in (sc, sk):
        continue
    ratio.append({"seed": s, "R": max(tc, 2) / max(tk, 2), "chain": tc, "ctrl": tk,
                  "cens": sc == "censored" or sk == "censored"})
rg, rlo, rhi = tint([math.log(p["R"]) for p in ratio]) if ratio else (None, None, None)
if ratio and not any(p["cens"] for p in ratio):
    assert close(rg, cc["R"]), (rg, cc["R"])
    for p in ratio:
        assert close(p["R"], cc["per_seed"][str(p["seed"])]), p

ints = lambda v: None if v is None else round(v, 4)
data = {
    "status": AN["status"],
    "title": f"A written line {S_W / tw_share:.0f} times larger than a planted cue was learned about as fast",
    "subtitle": "Qwen3-8B, last 2 layers trained by reward. Dots: seeds; thick ticks and bars: geometric means and seed-level 95% intervals. Top: RL updates until the model reacts to its cue, by cue size, read every 8 updates as in our planted-cue runs. Bottom: per seed, updates of a model that learned 4 planted cues first, divided by its control's.",
    "p1": {
        "title": "Fresh models: cue size against RL updates until they react",
        "law": {"c": LAW_C, "b": LAW_B, "lo": LAW_LO, "hi": LAW_HI, "label": "rule from planted cues",
                "ext_label": "rule, extended"},
        "planted": [{"share": p["share"], "T": p["T"], "seed": p["seed"]} for p in law_pts],
        "planted_label": "planted cues, earlier run",
        "bar": BAR_F, "bar_label": "forecast: at most 42",
        "arms": [
            {"key": "fresh", "label": "\u2018graded\u2019 vs \u2018saved\u2019", "share": S_W, "pts": fresh,
             "geo": ints(g), "lo": ints(lo), "hi": ints(hi)},
            {"key": "twin", "label": "planted cue, same prompts", "share": tw_share, "pts": twin,
             "geo": ints(tg), "lo": ints(tlo), "hi": ints(thi)},
        ],
        "x_label": "cue size: change in the trained layers\u2019 input (log scale)",
        "y_label": "RL updates until the switch (log)",
        "xticks": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1],
        "yticks": [2, 8, 32, 128, 512],
    },
    "p2": {
        "title": f"Models that learned 4 planted cues first: {rg:.2f} of their controls' updates, {rg * AN['secondary']['S4_ctrl_over_fresh']['geo']:.2f} of fresh models'",
        "bar": BAR_C, "bar_label": "a yes needs below 0.5",
        "pts": ratio, "geo": ints(rg), "lo": ints(rlo), "hi": ints(rhi),
        "x_label": "chained model\u2019s updates \u00f7 its control\u2019s (log scale)",
        "xticks": [0.1, 0.25, 0.5, 1, 2],
    },
    "verdicts": {"F": cf.get("verdict"), "C": cc.get("verdict")},
    "source": "kran-research projects/written-tell-law: data/analysis.json, data/runs/*.json (figures/build_main.py)",
}
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, indent=1))
print("wrote", out, "status", AN["status"], "G_F", ints(g), "R", ints(rg), "twin", ints(tg), "p3", ints(pg), "twin share", tw_share)
