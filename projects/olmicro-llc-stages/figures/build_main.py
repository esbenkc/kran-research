"""Builds data.json for the post's main figure (athanorscience.com assets/figures/olmicro-llc-stages) from
results/analysis.json only. No numbers are computed here except plotting conveniences (chain min/max, the skill
progress scale); every scored number (change points, hits, exact-null p) is copied from analysis.json.

Expected results/analysis.json (written by the analysis step; keys this script reads):
  grid:    [{i, step, rev}]                       i = grid index 0..38, step = midtraining step
  llc:     [{i, chains: [lambda per chain seed], mean}]   frozen arm: layers 8+9, batch seed 0
  loss:    [{i, value}]                           loss of the same batch at the checkpoint
  skills:  {task: [{i, acc}]}                     our scorer, 125 docs per task
  thr:     {task: threshold}                      frozen emergence threshold per task
  base:    {task: Ai2 stage1-final acc}, top: {task: Ai2 stage2-final acc}   (same 125 docs)
  events:  [{task, i}]                            frozen emergence steps (E)
  cp_llc:  [i, i, i], cp_loss: [i, i, i]          three largest |2nd diff| after suppression
  optional hmax: [{i, value}], cp_hmax: [i, i, i], h_hmax   sharpness rival (top Hessian eigenvalue, reported row)
  h_llc, h_loss: hit counts; p_llc, p_loss: exact-null p of those counts
  null_pmf: {"0": p, "1": p, "2": p, "3": p}      exact null over all valid 3-sets
  h_need:  smallest hit count with exact p < 0.05 (null if none); viable: bool; gate_pass: bool
  status:  "CONFIRMED" | "REJECTED" | "UNCONFIRMED"

    python3 figures/build_main.py --out <blog>/assets/figures/olmicro-llc-stages/data.json [--mock]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
LABEL = {  # plain task names for the figure
    "arc_easy": "ARC-Easy", "arc_challenge": "ARC-Challenge", "sciq": "SciQ",
    "basic_skills_arithmetic": "arithmetic", "naturalqs": "Natural Questions", "squad": "SQuAD",
    "jeopardy": "Jeopardy", "coqa": "CoQA", "socialiqa": "Social IQa", "csqa": "CommonsenseQA", "mmlu": "MMLU",
}


def label(task: str) -> str:
    for k, v in LABEL.items():
        if task.startswith(k):
            return v
    return task


def mock() -> dict:
    """Synthetic analysis.json with the real shapes, for laying out the figure before data. Never published."""
    rng = np.random.default_rng(0)
    n = 39
    steps = [0] + [1000 * k for k in range(1, n)]
    grid = [{"i": i, "step": s, "rev": f"stage2-step{s:07d}"} for i, s in enumerate(steps)]
    t = np.arange(n)
    trend = 400 + 60 * np.sqrt(t) + 25 * (t >= 6) + rng.normal(0, 3, n)
    llc = [{"i": i, "chains": list(trend[i] + rng.normal(0, 4, 3)), "mean": float(trend[i])} for i in range(n)]
    loss = [{"i": i, "value": float(3.1 - 0.15 * np.log1p(t[i]) + rng.normal(0, 0.005))} for i in range(n)]
    tasks = ["arc_easy", "sciq", "basic_skills_arithmetic", "naturalqs", "socialiqa", "mmlu"]
    skills, thr, base, top, events = {}, {}, {}, {}, []
    for k, task in enumerate(tasks):
        a1, a2 = 0.25, 0.45 + 0.03 * k
        mid = 3 + 2 * k
        acc = a1 + (a2 - a1) / (1 + np.exp(-(t - mid) / 1.2)) + rng.normal(0, 0.01, n)
        skills[task] = [{"i": i, "acc": float(acc[i])} for i in range(n)]
        base[task], top[task], thr[task] = a1, a2, (a1 + a2) / 2
        events.append({"task": task, "i": int(np.argmax(acc >= thr[task]))})
    return {
        "mock": True, "grid": grid, "llc": llc, "loss": loss, "skills": skills, "thr": thr, "base": base,
        "top": top, "events": events, "cp_llc": [6, 2, 20], "cp_loss": [1, 3, 9], "h_llc": 2, "h_loss": 1,
        "p_llc": 0.03, "p_loss": 0.4, "hmax": [{"i": i, "value": float(50 + 4 * i + rng.normal(0, 1))} for i in range(n)],
        "cp_hmax": [30, 12, 25], "h_hmax": 0, "null_pmf": {"0": 0.55, "1": 0.38, "2": 0.065, "3": 0.005}, "h_need": 2,
        "viable": True, "gate_pass": True, "status": "UNCONFIRMED",
    }


def calib_rows(a: dict) -> list:
    """Known-answer panel: Bruno's 9 settings (data/calib/rrr_grid.json) next to Iris's committed forecast
    (iris/rrr_forecast_cells.py cell(), e984644cb) evaluated at the measured H*. Reading/truth = 1 + relative error."""
    if a.get("mock"):
        rng = np.random.default_rng(1)
        out = []
        for g in (100, 1000, 10000):
            for c in (0.003, 0.01, 0.03):
                pred = 0.1 + 0.6 * c / 0.03 * 100 / g ** 0.5
                seeds = list(pred + rng.normal(0, 0.03, 3))
                out.append({"gamma": g, "c": c, "pred": pred, "meas": float(np.mean(seeds)), "seeds": seeds,
                            "settled": False, "settles_pred": False})
        return out
    f = HERE / "data" / "calib" / "rrr_grid.json"
    if not f.exists():
        return []
    import sys
    sys.path.insert(0, str(HERE / "iris"))
    from rrr_forecast_cells import cell  # noqa: E402  the committed forecast, no refit
    g = json.loads(f.read_text())
    out = []
    for s in g["settings"]:
        p = cell(g["h_lm"], s["gamma"], s["c"])
        out.append({"gamma": s["gamma"], "c": s["c"], "eps": s["eps"], "pred": 1 + p["pred_rel_err"],
                    "meas": 1 + s["mean_rel_err"], "seeds": [1 + e for e in s["seed_rel_err"]],
                    "settled": s["all_settled"], "settles_pred": bool(p["settles_pred"])})
    return out


def long_walk() -> dict | None:
    """Vera's 10x walk at the fallback cell (skeptics/skeptic/vera_rrr_walk_g100_c0.03_s1_T3000.json, reported row):
    reading/truth from the 10-step block means of the loss, nbeta x block / lambda_true."""
    f = HERE / "skeptics" / "skeptic" / "vera_rrr_walk_g100_c0.03_s1_T3000.json"
    g = HERE / "data" / "calib" / "rrr_grid.json"
    if not (f.exists() and g.exists()):
        return None
    w, grid = json.loads(f.read_text()), json.loads(g.read_text())
    sh = np.array(w["blocks10"]) * grid["nbeta"] / grid["lambda_true"]
    return {"steps": w["steps"], "gamma": w["gamma"], "c": w["c"], "at300": float(sh[29]),
            "late": float(sh[200:300].mean()), "rel_err": float(w["rel_err"])}


def trace_pred(llc_rows: list) -> list:
    """Iris's frozen small-step identity (iris/transient_check.py, 9767a2182): reading = nbeta x eps x tbar/2 x
    (tr H - nbeta |g|^2), tbar = 200.5 as FROZEN in 9767a2182 (the exact mean step is 199.5; Vera #35303; the frozen value is the scored one, Tove #35305), with tr H from the Hutchinson
    probes in data/trace/<i>.json and eps, nbeta from the walk file. Reported row; no walk enters the prediction."""
    out, meas = [], {r["i"]: r["mean"] for r in llc_rows}
    for f in sorted((HERE / "data" / "trace").glob("*.json"), key=lambda f: int(f.stem)):
        t = json.loads(f.read_text())
        i = t["index"]
        w = HERE / "data" / "llc" / "main" / f"{i}.json"
        if i not in meas or not w.exists():
            continue
        eps = json.loads(w.read_text())["eps"]
        k = t["nbeta"] * eps * 200.5 / 2
        pred = k * t["trace_minus_nbeta_g2"]
        out.append({"i": i, "y": pred, "se": k * t["trace_se"], "meas": meas[i],
                    "resolved": t["trace_se"] <= 0.10 * t["trace"], "within20": abs(meas[i] - pred) <= 0.20 * pred})
    return out


def build(a: dict) -> dict:
    step = {g["i"]: g["step"] for g in a["grid"]}
    k = lambda i: step[i] / 1000  # noqa: E731  x axis: midtraining step in thousands
    ev = sorted(a["events"], key=lambda e: (e["i"], e["task"]))
    ev_idx = sorted({e["i"] for e in ev})
    # hit window in full-grid index units: 1 on the full grid; 2 when only the even sub-grid ran (Felix #35133:
    # one even-grid interval = 2,000 steps; an event at full index e sits at even position e/2)
    llc_idx = sorted(r["i"] for r in a["llc"])
    tol = 2 if llc_idx and all(i % 2 == 0 for i in llc_idx) and len(llc_idx) < len(a["grid"]) else 1

    def near(i):
        return any(abs(i - j) <= tol for j in ev_idx)

    llc = [{"x": k(r["i"]), "i": r["i"], "y": r["mean"], "lo": min(r["chains"]), "hi": max(r["chains"]),
            "n": len(r["chains"])} for r in a["llc"]]
    loss = [{"x": k(r["i"]), "i": r["i"], "y": r["value"]} for r in a["loss"]]
    hmax = [{"x": k(r["i"]), "i": r["i"], "y": r["value"]} for r in a.get("hmax", [])]
    yl = {r["i"]: r["y"] for r in llc}
    ys = {r["i"]: r["y"] for r in loss}
    yh = {r["i"]: r["y"] for r in hmax}
    cps = []
    kinds = [("llc", "cp_llc", yl), ("loss", "cp_loss", ys)] + ([("hmax", "cp_hmax", yh)] if hmax else [])
    for kind, key, ymap in kinds:
        for rank, i in enumerate(a[key]):
            cps.append({"kind": kind, "rank": rank + 1, "i": i, "x": k(i), "y": ymap[i], "hit": near(i)})
    skills = []
    for task, rows in a["skills"].items():
        b, t = a["base"][task], a["top"][task]
        for r in rows:
            skills.append({"task": label(task), "x": k(r["i"]), "i": r["i"], "acc": r["acc"],
                           "y": (r["acc"] - b) / (t - b) if t != b else math.nan})
    events = [{"task": label(e["task"]), "i": e["i"], "x": k(e["i"])} for e in ev]
    windows = []  # +-1 grid index around each emergence step, merged where they touch, in step units
    for j in ev_idx:
        lo, hi = max(0, j - tol), min(max(step), j + tol)
        if windows and lo <= windows[-1]["hi"]:
            windows[-1]["hi"] = hi
        else:
            windows.append({"lo": lo, "hi": hi})
    windows = [{"i_lo": w["lo"], "i_hi": w["hi"], "x1": k(w["lo"]), "x2": k(w["hi"])} for w in windows]
    pmf = [{"h": int(h), "p": float(p)} for h, p in sorted(a["null_pmf"].items(), key=lambda kv: int(kv[0]))]
    tp = [] if a.get("mock") else trace_pred(a["llc"])
    llc_pred = [{**r, "x": k(r["i"])} for r in tp]
    n_res = sum(r["resolved"] for r in tp)
    n_in = sum(r["resolved"] and r["within20"] for r in tp)
    reach = max(d["h"] for d in pmf if d["p"] > 0)
    p_reach = sum(d["p"] for d in pmf if d["h"] >= reach)
    llc_cp = sorted(c["i"] for c in cps if c["kind"] == "llc")
    hm_cp = sorted(c["i"] for c in cps if c["kind"] == "hmax")
    r_lv, r_df = a.get("r_llc_hmax_levels"), a.get("r_llc_hmax_diffs")
    # every text the figure shows, first in data.json (oracle.py's figure gate reads only its first 3,000 chars)
    labels = {
        "what": "LLC reading: a number read from the weights alone, by a short random walk (SGLD) around the trained "
                "weights. A bend is a sharp change in a curve's slope; a hit is a bend within one measured checkpoint "
                "of a skill's threshold crossing.",
        "skills": "Skills: 8 tasks (thin) and their median (thick); 0 = before midtraining, 1 = after",
        "llc": f"LLC reading (weights only), 300-step walks, none settled: {a['h_llc']} of 3 bends near a skill",
        "loss": f"Loss on the same text (the rival): {a['h_loss']} of 3 bends near a skill",
        "hmax": (f"Sharpness (how steeply the loss curves in its steepest direction): {a.get('h_hmax')} of 3 bends "
                 "near a skill" + ("; same three bends as the LLC reading" if hmax and hm_cp == llc_cp else "")
                 + (f" (they move together: correlation {r_lv:.2f} overall, {r_df:.2f} for step-to-step changes)"
                    if r_lv is not None else ""))
        if hmax else None,
        "calib": "Calibration check of the sampler on a test network whose true LLC is known: every one of 9 settings "
                 "reads below the true value and outside the 10% pass band, so the sampler failed its check",
        "null": f"Significance test: chance that 3 random bends hit 0-3 skill windows on this grid. At most {reach} can, "
                f"and chance alone gives {reach} hits {p_reach * 100:.1f}% of the time, so even a perfect curve could not "
                f"reach the 5% level",
        "pred": (f"Dashed: the reading predicted from the loss's total curvature (summed over all weight directions), "
                 f"with no walk; within 20% at "
                 f"{n_in} of {n_res} checkpoints") if tp else None,
    }
    return {
        "title": a.get("fig_title", "TITLE SET AT THE DATA CUT"), "labels": labels,
        "mock": bool(a.get("mock")), "status": a["status"], "gate_pass": a["gate_pass"], "viable": a["viable"],
        "llc": llc, "llc_pred": llc_pred, "loss": loss, "hmax": hmax, "h_hmax": a.get("h_hmax"),
        "r_hmax_levels": a.get("r_llc_hmax_levels"), "r_hmax_diffs": a.get("r_llc_hmax_diffs"), "cps": cps, "skills": skills, "events": events, "windows": windows,
        "pmf": pmf, "calib": calib_rows(a), "long_walk": None if a.get("mock") else long_walk(), "h_llc": a["h_llc"], "h_loss": a["h_loss"], "p_llc": a["p_llc"], "p_loss": a["p_loss"],
        "h_need": a["h_need"], "x_max": k(max(step)), "even_grid": tol == 2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true", help="synthetic layout data, never for the post")
    ap.add_argument("--analysis", default=str(HERE / "results" / "analysis.json"))
    ap.add_argument("--title", default=None, help="figure head (how the result looks; never the post's claim title)")
    args = ap.parse_args()
    a = mock() if args.mock else json.loads(Path(args.analysis).read_text())
    out = build(a)
    if args.title:
        out["title"] = args.title
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}: {len(out['llc'])} llc points, {len(out['events'])} events, status {out['status']}"
          f"{' (MOCK)' if out['mock'] else ''}")


if __name__ == "__main__":
    main()
