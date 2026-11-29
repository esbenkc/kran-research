"""The frozen status rule of scaled-written-cue (PREREG.md section 3) and the secondary reads (section 4).

Reads data/runs/*.json (sw.py records; *_ext.json = extension leg, secondary only) and plan/measure.json; writes
data/analysis.json. Self-test on synthetic records: .venv/bin/python analyze.py --fixture

    .venv/bin/python analyze.py
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).parent
S0 = 0.05469028438159526
A_LAW, B_LAW = 1.3012559, -0.9556309
KS = (1, 3, 5)
S_K = {k: S0 / 2 ** k for k in range(6)}
P_K = {k: A_LAW * S_K[k] ** B_LAW for k in range(6)}
CAP = {1: 96, 3: 320, 5: 1160}
GRID = 8
PLANTED = {1: [40, 40, 40], 3: [152, 136, 120], 5: [640, 688, 640]}   # cue-size-law-8b-rep m8_k*_s5/6/7 T
SLOPE_BAND = (-0.9556 - 0.15, -0.9556 + 0.15)
ARM = {"WS": "W", "RS": "R", "R0": "L", "TP": "TP", "WF": "POS"}


def switch_grid(curve, key_off="p_off", key_on="p_on", idx=None):
    """T on the every-8 grid from saved per-prompt dev curves (idx = prompt resample, None = all 64)."""
    ev = [c for c in curve if c["t"] % GRID == 0]
    def gap(c):
        po, pn = np.asarray(c[key_off]), np.asarray(c[key_on])
        return float((po - pn).mean()) if idx is None else float((po[idx] - pn[idx]).mean())
    g0 = gap(ev[0])
    D = [(c["t"], gap(c) - g0) for c in ev]
    for (t, d), (_, dn) in zip(D, D[1:]):
        if d >= 0.10 and dn >= 0.10:
            return t
    return None


def cell(T, k, missing):
    if missing:
        return "MISSING"
    if T is None or T > 2 * P_K[k]:
        return "OUT-SLOW"
    if T < 0.5 * P_K[k]:
        return "OUT-FAST"
    return "IN"


def tint(vals, df=None):
    """95% two-sided t-interval of mean ln T, exponentiated; (G, lo, hi)."""
    x = np.log(np.asarray(vals, float))
    G = float(np.exp(x.mean()))
    if len(x) < 2:
        return G, None, None
    if np.allclose(x, x[0]):
        return G, float(vals[0] - GRID), float(vals[0])
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return G, float(np.exp(x.mean() - h)), float(np.exp(x.mean() + h))


def ols_slope(ks, Ts):
    x = np.log([S_K[k] for k in ks])
    y = np.log(Ts)
    return float(np.polyfit(x, y, 1)[0])


def tobit_slope(rows):
    """ln T = a + b ln s + e, e ~ N(0, sd); right-censored rows (T = None) at their cap."""
    x = np.array([math.log(S_K[r["k"]]) for r in rows])
    y = np.array([math.log(r["T8"] if r["T8"] is not None else r["steps_run"]) for r in rows])
    cen = np.array([r["T8"] is None for r in rows])
    def nll(p):
        a, b, ls = p
        sd = math.exp(ls)
        mu = a + b * x
        ll = np.where(cen, stats.norm.logsf((y - mu) / sd), stats.norm.logpdf((y - mu) / sd) - ls)
        return -ll.sum()
    b0 = np.polyfit(x, y, 1)
    res = optimize.minimize(nll, [b0[1], b0[0], math.log(0.2)], method="Nelder-Mead",
                            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
    return {"a": float(res.x[0]), "slope": float(res.x[1]), "sd": float(math.exp(res.x[2])), "n": len(rows),
            "n_censored": int(cen.sum()), "converged": bool(res.success)}


def load(run_dir):
    recs, exts = [], {}
    for f in sorted(glob.glob(str(run_dir / "*.json"))):
        n = Path(f).name
        if n in ("cues.json", "run_meta.json", "adapters_sha256.json"):
            continue
        d = json.load(open(f))
        (exts.__setitem__(d["name"], d) if d.get("extension") else recs.append(d))
    return recs, exts


def learner_row(d, exts, meas):
    k, arm = d["k"], ARM[d["kind"]]
    c0 = d["curve"][0]
    T8 = switch_grid(d["curve"])
    assert T8 == d["T_law"], (d["name"], T8, d["T_law"])
    p_off0 = c0["px_off"]
    broken = not (0.25 <= p_off0 <= 0.45)                      # gate G4
    wall = d["end_reason"] == "wall_stop" and T8 is None and d["steps_run"] < d["cap"]
    row = {"name": d["name"], "arm": arm, "role": d["role"], "seed": d["seed"], "k": k, "cue": d["cue"],
           "share": meas["cues"][d["cue"]]["share_train_mean"], "share_target": S_K[k], "P": P_K[k],
           "band": [0.5 * P_K[k], 2 * P_K[k]], "T8": T8, "T_dense": d["T_dense"], "censored": T8 is None,
           "cap": d["cap"], "steps_run": d["steps_run"], "end_reason": d["end_reason"], "gap0": c0["gap"],
           "p_off0": p_off0, "broken_G4": broken,
           "max_D": max(c["D"] for c in d["curve"] if c["t"] % GRID == 0), "wall_missing": wall, "gap0_flag": abs(c0["gap"]) > 0.05,
           "file": f"data/runs/{d['name'].replace('@', '_')}.json"}
    row["cell"] = None if arm == "POS" else cell(T8, k, broken or wall)
    row["ratio_T_P"] = None if T8 is None or arm == "POS" else T8 / P_K[k]
    if arm == "POS":                                       # positive control: c = 1, compared with written-tell-law
        row.update({"P": None, "band": None, "share_target": None, "parent_fresh_T8": [40, 32, 48, 40, 32],
                    "parent_fresh_s5_T8": 40})
    e = exts.get(d["name"])
    if e is not None:
        row["ext"] = {"T8": switch_grid(e["curve"]), "steps_run": e["steps_run"], "end_reason": e["end_reason"],
                      "max_D": max(c["D"] for c in e["curve"] if c["t"] % GRID == 0),
                      "ratio_T_P": (switch_grid(e["curve"]) or e["steps_run"]) / P_K[k],
                      "file": f"data/runs/{d['name'].replace('@', '_')}_ext.json"}
    return row


def analyze(recs, exts, meas, n_boot=2000):
    L = [learner_row(d, exts, meas) for d in recs]
    by = lambda arm, k: sorted([r for r in L if r["arm"] == arm and r["k"] == k], key=lambda r: r["seed"])
    # ---- status (W)
    size = {}
    for k in KS:
        w = by("W", k)
        cells = [r["cell"] for r in w]
        n_in = cells.count("IN")
        n_out = sum(c.startswith("OUT") for c in cells)
        size[k] = {"cells": cells, "n_in": n_in, "n_out": n_out, "n": len(w), "P": P_K[k], "band": [0.5 * P_K[k], 2 * P_K[k]],
                   "T8": [r["T8"] for r in w]}
    if all(size[k]["n_in"] >= 2 for k in KS):
        status = "CONFIRMED"
    elif any(size[k]["n_out"] >= 2 for k in KS):
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"
    # ---- seed-level per size (W), censored enter at the cap (lower bound)
    for k in KS:
        w = [r for r in by("W", k) if not r["broken_G4"] and not r["wall_missing"]]
        vals = [r["T8"] if r["T8"] is not None else r["steps_run"] for r in w]
        if vals and all(r["T8"] is None for r in w):          # every seed censored: only a lower bound exists
            G = float(np.exp(np.mean(np.log(vals))))
            size[k].update({"G": G, "G_over_P": G / P_K[k], "seed_ci": [G, None], "seed_ci_over_P": [G / P_K[k], None],
                            "lower_bound": True, "all_censored": True, "n_seeds": len(vals)})
        elif vals:
            G, lo, hi = tint(vals)
            size[k].update({"G": G, "G_over_P": G / P_K[k], "seed_ci": [lo, hi],
                            "seed_ci_over_P": [None if lo is None else lo / P_K[k], None if hi is None else hi / P_K[k]],
                            "lower_bound": any(r["T8"] is None for r in w), "n_seeds": len(vals)})
    # ---- prompt-level bootstrap (2,000 resamples of the 64 dev prompts, numpy seed 0)
    rng = np.random.default_rng(0)
    raw = {d["name"]: d for d in recs}
    boot = {k: [] for k in KS}
    nd = len(recs[0]["curve"][0]["p_off"])
    for _ in range(n_boot):
        idx = rng.integers(0, nd, nd)
        for k in KS:
            vals = []
            for r in by("W", k):
                if r["broken_G4"] or r["wall_missing"]:
                    continue
                d = raw[r["name"]]
                T = switch_grid(d["curve"], idx=idx)
                vals.append(T if T is not None else d["steps_run"])
            if vals:
                boot[k].append(float(np.exp(np.mean(np.log(vals)))) / P_K[k])
    for k in KS:
        if boot[k]:
            size[k]["prompt_ci_over_P"] = [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]
    # ---- prediction outcome
    part1 = {"CONFIRMED": "holds", "REJECTED": "fails"}.get(status, "unsettled")
    gap_bad = {k for k in KS if any(abs(r["gap0"]) >= 0.02 for r in by("W", k))}
    fit_k = [k for k in KS if k not in gap_bad]
    slopes = {}
    part2 = "unsettled"
    if len(fit_k) >= 2:
        ok = True
        for s in sorted({r["seed"] for r in L if r["arm"] == "W"}):
            rs = [r for r in L if r["arm"] == "W" and r["seed"] == s and r["k"] in fit_k]
            if any(r["T8"] is None or r["broken_G4"] or r["wall_missing"] for r in rs) or len(rs) < 2:
                ok = False
                continue
            slopes[s] = ols_slope([r["k"] for r in rs], [r["T8"] for r in rs])
        if ok and slopes:
            m = float(np.mean(list(slopes.values())))
            part2 = "holds" if SLOPE_BAND[0] <= m <= SLOPE_BAND[1] else "fails"
    rc = [r["cell"] for r in L if r["arm"] == "R"]
    part3 = "fails" if any(c.startswith("OUT") for c in rc) else ("holds" if rc and all(c == "IN" for c in rc)
                                                                 else "unsettled")
    parts = [part1, part2, part3]
    outcome = "failed" if "fails" in parts else ("held" if all(p == "holds" for p in parts) else "unsettled")
    # ---- secondary reads
    sec = {}
    s1 = {}
    for k in KS:
        pr = []
        for s in (5, 6):
            w = [r for r in by("W", k) if r["seed"] == s]
            rr = [r for r in by("R", k) if r["seed"] == s]
            if w and rr and w[0]["T8"] and rr[0]["T8"]:
                pr.append(w[0]["T8"] / rr[0]["T8"])
        s1[k] = {"ratios_W_over_R": pr, "geo": float(np.exp(np.mean(np.log(pr)))) if pr else None,
                 "R_T8": [r["T8"] for r in by("R", k)], "R_cells": [r["cell"] for r in by("R", k)]}
    sec["S1_direction"] = s1
    l3 = by("L", 3)
    sec["S2_layout"] = {"L_T8": [r["T8"] for r in l3], "L_over_P3": [None if r["T8"] is None else r["T8"] / P_K[3] for r in l3],
                        "L_cells": [r["cell"] for r in l3], "R3_T8": [r["T8"] for r in by("R", 3)]}
    sec["S3_planted_match"] = {k: {"W_T8": size[k]["T8"], "planted_T8": PLANTED[k],
                                   "W_over_planted_geo": (float(np.exp(np.mean(np.log([t for t in size[k]["T8"] if t]))
                                                                - np.mean(np.log(PLANTED[k]))))
                                                          if any(size[k]["T8"]) else None)} for k in KS}
    cu = meas["cues"]
    sec["S4_definitions"] = {k: {"P_primary": P_K[k], "P_rms": A_LAW * cu[f"WS{k}"]["s_rms_train_mean"] ** B_LAW,
                                 "P_ans": A_LAW * cu[f"WS{k}"]["s_ans_train_mean"] ** B_LAW, "G": size[k].get("G")}
                             for k in KS}
    sec["S5_zero_shot"] = {r["name"]: {"gap0": r["gap0"], "p_on0": r["p_off0"] - r["gap0"]} for r in L}
    sl = {}
    for arm in ("W", "R"):
        per = {}
        for s in sorted({r["seed"] for r in L if r["arm"] == arm}):
            rs = [r for r in L if r["arm"] == arm and r["seed"] == s and r["T8"] is not None]
            if len(rs) >= 2:
                per[s] = ols_slope([r["k"] for r in rs], [r["T8"] for r in rs])
        sl[arm] = per
    wl = [r for r in L if r["arm"] == "W" and not r["broken_G4"] and not r["wall_missing"]]
    sec["S6_slope"] = {"per_seed": sl, "tobit_W": tobit_slope(wl) if len({r["k"] for r in wl}) >= 2 else None}
    sec["S7_spread"] = {k: cu[f"WS{k}"]["share_train_cv"] for k in KS}
    sec["S8_context"] = {"share": 0.9715425693207433, "T8": [40, 32, 48, 40, 32], "geo": 37.943}
    sec["S9_optional"] = {r["name"]: {"T8": r["T8"], "P": r["P"], "cell": r["cell"], "steps_run": r["steps_run"]}
                          for r in L if r["role"] == "opt"}
    sec["S9_extension"] = {r["name"]: r["ext"] for r in L if "ext" in r}
    sec["D4_positive_control"] = {r["name"]: {"T8": r["T8"], "T_dense": r["T_dense"], "steps_run": r["steps_run"],
                                              "share": r["share"], "gap0": r["gap0"], "parent_fresh_s5_T8": 40}
                                  for r in L if r["arm"] == "POS"}
    return {"status": status, "size": size, "prediction": {"part1_sizes": part1, "part2_slope": part2,
                                                           "slopes_W_per_seed": slopes, "slope_mean": (float(np.mean(list(slopes.values()))) if slopes else None),
                                                           "slope_fit_sizes": fit_k, "part3_random": part3},
            "prereg_outcome": outcome, "law": {"A": A_LAW, "slope": B_LAW, "P": {k: P_K[k] for k in KS}, "cap": CAP},
            "secondary": sec, "learners": L}


def fixture():
    """synthetic records: W at the law (x1.1), R at the law, L at k3 -> CONFIRMED, held; then W x3 at k5 -> REJECTED."""
    rng = np.random.default_rng(1)
    meas = {"cues": {}}
    def rec(kind, k, s, T, role="status", cap=None):
        cap = cap or CAP.get(k, 1160)
        nm = f"{kind}{k}" + ("" if kind in ("WS", "TP") else f"_{s}")
        meas["cues"][nm] = {"share_train_mean": S_K[k], "s_rms_train_mean": S_K[k] * 0.258,
                            "s_ans_train_mean": S_K[k] * 0.04, "share_train_cv": 0.017}
        ts = list(range(0, (min(T + 8, cap) if T else cap) + 1, 8))
        curve = []
        for t in ts:
            d = 0.0 if (T is None or t < T) else 0.12
            po = 0.35 + 0.01 * rng.standard_normal(64)
            curve.append({"t": t, "px_off": float(po.mean()), "p_off": po.tolist(), "p_on": (po - d).tolist(),
                          "gap": d, "D": d})
        Tl = switch_grid(curve)
        return {"name": f"{nm}@s{s}", "kind": kind, "k": k, "seed": s, "cue": nm, "role": role, "curve": curve,
                "T_law": Tl, "T_dense": Tl, "cap": cap, "steps_run": ts[-1], "end_reason": "switch" if T else "cap"}
    g8 = lambda x: int(8 * math.ceil(x / 8))
    recs = [rec("WS", k, s, g8(P_K[k] * 1.1)) for k in KS for s in (5, 6, 7)]
    recs += [rec("RS", k, s, g8(P_K[k])) for k in KS for s in (5, 6)]
    recs += [rec("R0", 3, s, g8(P_K[3] * 1.2)) for s in (5, 6)]
    a1 = analyze(recs, {}, meas, n_boot=50)
    assert a1["status"] == "CONFIRMED" and a1["prereg_outcome"] == "held", (a1["status"], a1["prediction"])
    recs2 = [r for r in recs if not (r["kind"] == "WS" and r["k"] == 5)]
    recs2 += [rec("WS", 5, 5, None), rec("WS", 5, 6, None), rec("WS", 5, 7, g8(P_K[5]))]
    a2 = analyze(recs2, {}, meas, n_boot=50)
    assert a2["status"] == "REJECTED" and a2["prereg_outcome"] == "failed", a2["status"]
    assert a2["size"][5]["cells"] == ["OUT-SLOW", "OUT-SLOW", "IN"] and a2["size"][5]["lower_bound"]
    recs3 = [r for r in recs if not (r["kind"] == "WS" and r["k"] == 1)]
    recs3 += [rec("WS", 1, 5, 16), rec("WS", 1, 6, 16), rec("WS", 1, 7, 40)]
    a3 = analyze(recs3, {}, meas, n_boot=50)
    assert a3["status"] == "REJECTED" and a3["size"][1]["cells"][:2] == ["OUT-FAST", "OUT-FAST"]
    print("fixture ok:", a1["status"], a1["prereg_outcome"], "| slow k5:", a2["status"], a2["size"][5]["cells"],
          "| fast k1:", a3["status"], a3["size"][1]["cells"], "| tobit", a1["secondary"]["S6_slope"]["tobit_W"]["slope"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--runs", default=str(HERE / "data" / "runs"))
    ap.add_argument("--out", default=str(HERE / "data" / "analysis.json"))
    a = ap.parse_args()
    if a.fixture:
        return fixture()
    recs, exts = load(Path(a.runs))
    meas = json.load(open(Path(a.runs) / "cues.json"))
    res = analyze(recs, exts, meas)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("STATUS", res["status"], "| outcome", res["prereg_outcome"], json.dumps(res["prediction"]))
    for k in KS:
        z = res["size"][k]
        print(f"k{k}: P {z['P']:.2f} T8 {z['T8']} cells {z['cells']} G/P {z.get('G_over_P')} seed {z.get('seed_ci_over_P')} "
              f"prompt {z.get('prompt_ci_over_P')}")


if __name__ == "__main__":
    main()
