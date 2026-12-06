"""Mechanical scoring of PREREG.md section 2 (Bruno). Reads data/<series>/<rev>.json, writes results/analysis.json
and results/curves.csv. No judgement: every branch below is a line of the FROZEN RULE.

usage: python score.py [--allow-partial]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
PY_SERIES = ["pythia-seed0", "pythia-seed1", "pythia-seed2", "pythia-seed3"]
PY_GRID = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000,
           48000, 64000, 96000, 143000]
OLM_COARSE = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 161186]
OLM_DENSE = list(range(0, 10001, 1000)) + [12000, 14000, 16000, 20000, 24000, 28000, 32000, 40000, 48000, 64000,
                                           80000, 96000, 112000, 128000, 144000, 161186]
WARMUP_END = {"pythia": 1430, "olmicro": 2000}
END_STEP = {"pythia": 143000, "olmicro": 161186}


def rev_name(series, step):
    return f"stage1-step{step:07d}" if series == "olmicro" else f"step{step}"


def load(series, grid):
    rows = []
    for s in grid:
        p = HERE / "data" / series / f"{rev_name(series, s)}.json"
        rows.append(json.loads(p.read_text()) if p.exists() else None)
    return rows


def birth(R):
    """2(4): B = first interval (t1, t2) with R(t1) <= 100 < R(t2)."""
    for i in range(len(R) - 1):
        if R[i] <= 100 < R[i + 1]:
            return i
    return None


def rule(dX, dL, B):
    """2(5) null (B), as vera_rule_sim.py:16-30: OLS on C, 10-neighbour unscaled MAD, z = e / m."""
    n = len(dX)
    C = [i for i in range(n) if i != 0 and i != B]
    X = np.c_[np.ones(len(C)), dL[C]]
    coef, *_ = np.linalg.lstsq(X, dX[C], rcond=None)
    e = dX - (coef[0] + coef[1] * dL)
    z = np.full(n, np.nan)
    for i in range(1, n):
        cand = [j for j in C if j != i]
        near = sorted(cand, key=lambda j: (abs(j - i), j))[:10]
        r = e[near]
        m = np.median(np.abs(r - np.median(r)))
        z[i] = e[i] / m
    others = -z[C]
    q95 = float(np.quantile(others, 0.95))
    sB = float(-z[B])
    ok = bool(dX[B] < 0 and sB >= 2 * q95 and sB > others.max() and len(C) >= 19)
    return {"pass": ok, "score": sB, "q95": q95, "q50": float(np.median(others)), "max_other": float(others.max()),
            "n_C": len(C), "dX_B": float(dX[B]), "e_B": float(e[B]), "coef": [float(coef[0]), float(coef[1])],
            "z": [None if np.isnan(v) else float(v) for v in z], "ratio_to_q95": sB / q95 if q95 > 0 else None,
            "cond": {"drop": bool(dX[B] < 0), "2x_q95": bool(sB >= 2 * q95), "rank1": bool(sB > others.max()),
                     "nC>=19": len(C) >= 19}}


def outlier_split(series, step, thr=100.0):
    """Row (2(7)): F on outlier tokens (any layer with token max |h| > thr x layer median) vs the other tokens."""
    p = HERE / "data" / series / f"{rev_name(series, step)}"
    j = json.loads(p.with_suffix(".json").read_text())
    a = np.load(p.with_suffix(".npz"))
    med = np.array(j["median_abs"])[:, None, None]
    out_tok = (a["tok_max"] / med > thr).any(0)                     # (N, S)
    near = a["near_counts"].astype(np.float64)                     # (L, N, S)
    nearp = a["near_counts_placebo"].astype(np.float64)
    nrow, nrowp = j["n_rows_gate"], j["n_rows_placebo"]
    f_out = float(near[:, out_tok].mean() / nrow) if out_tok.any() else None
    f_oth = float(near[:, ~out_tok].mean() / nrow)
    p_out = float(nearp[:, out_tok].mean() / nrowp) if out_tok.any() else None
    p_oth = float(nearp[:, ~out_tok].mean() / nrowp)
    pos = np.argwhere(out_tok)
    return {"n_outlier_tokens": int(out_tok.sum()), "F_outlier": f_out, "F_other": f_oth,
            "P_outlier": p_out, "P_other": p_oth,
            "first_pos_share": float((pos[:, 1] == 0).mean()) if len(pos) else None,
            "outlier_positions_hist": np.bincount(pos[:, 1], minlength=1).tolist()[:8] if len(pos) else []}


def score_series(series, grid, allow_partial):
    kind = "olmicro" if series == "olmicro" else "pythia"
    rows = load(series, grid)
    have = [r is not None for r in rows]
    res = {"series": series, "grid": grid, "n_scored": int(sum(have))}
    if not all(have):
        res["missing"] = [g for g, h in zip(grid, have) if not h]
        if not allow_partial:
            res["status"] = "INCOMPLETE"
            return res
        rows = [r for r in rows if r is not None]
        grid = [g for g, h in zip(grid, have) if h]
        if not rows:
            res["status"] = "INCOMPLETE"
            return res
    R = [r["R"] for r in rows]
    Fv = np.array([r["F"] for r in rows])
    Pv = np.array([r["P"] for r in rows])
    Lv = np.array([r["loss"] for r in rows])
    res.update({"steps": grid, "R": R, "F": Fv.tolist(), "P": Pv.tolist(), "loss": Lv.tolist(),
                "R_lstar": [r["R_lstar"] for r in rows], "argmax": [r["argmax"][r["R_lstar"]] for r in rows]})
    # first-class row (Tove #35744): F on outlier tokens vs the other tokens at every scored checkpoint
    split = []
    for st in grid:
        try:
            split.append(outlier_split(series, st))
        except FileNotFoundError:
            split.append(None)
    res["outlier_F"] = [None if o is None else o["F_outlier"] for o in split]
    res["other_F"] = [None if o is None else o["F_other"] for o in split]
    res["n_outlier_tokens"] = [None if o is None else o["n_outlier_tokens"] for o in split]
    res["outlier_P"] = [None if o is None else o["P_outlier"] for o in split]
    res["other_P"] = [None if o is None else o["P_other"] for o in split]
    res["outlier_first_pos_share"] = [None if o is None else o["first_pos_share"] for o in split]
    B = birth(R)
    if B is None and res.get("missing"):
        res["status"] = "INCOMPLETE" if not rows else "NO_BIRTH_YET"
        res["valid"] = False
        res["series_pass"] = False
        return res
    if B is None:
        res["status"] = "ABSENT"
        res["valid"] = False
        res["series_pass"] = False
        return res
    t1, t2 = grid[B], grid[B + 1]
    res.update({"B": B, "t1": t1, "t2": t2, "R_t1": R[B], "R_t2": R[B + 1], "sharp": R[B] < 20,
                "birth_fraction": t2 / END_STEP[kind], "contains_warmup_end": t1 < WARMUP_END[kind] <= t2})
    if t1 == 0:
        res["status"] = "DEAD"
        res["valid"] = False
        res["series_pass"] = False
        return res
    dF, dP, dL = np.diff(Fv), np.diff(Pv), np.diff(Lv)
    g = rule(dF, dL, B)
    pl = rule(dP, dL, B)
    res.update({"status": "BORN", "valid": True, "gate": g, "placebo": pl,
                "series_pass": bool(g["pass"] and not pl["pass"]),
                "near_miss": bool((not (g["pass"] and not pl["pass"])) and g["score"] >= g["q50"]),
                "below_median": bool(g["score"] < g["q50"])})
    # EXPLORATORY rows (Tove #35875; post hoc, no status weight)
    lgR = np.diff(np.log(np.array(R)))
    dFP = dF - dP
    res["exploratory"] = {
        "steepest_logR_growth_interval": [grid[int(np.argmax(lgR))], grid[int(np.argmax(lgR)) + 1]],
        "steepest_logR_growth_factor": float(np.exp(lgR.max())),
        "biggest_F_drop_interval": [grid[int(np.argmin(dF))], grid[int(np.argmin(dF)) + 1]],
        "biggest_F_drop": float(dF.min()),
        "gate_minus_placebo_rule_at_B": rule(dFP, dL, B),
        "gate_minus_placebo_dFP": dFP.tolist(),
        "gate_z_at_steepest_growth": g["z"][int(np.argmax(lgR))],
    }
    # rows
    others = [i for i in range(1, len(dF)) if i != B]
    res["uniform_rank"] = {"rank_of_dF_B_most_negative": int(1 + sum(dF[i] < dF[B] for i in others)),
                           "n_other": len(others)}
    if all("batch1" in r for r in rows):
        b1 = [r["batch1"] for r in rows]
        R1 = [b["R"] for b in b1]
        B1 = birth(R1)
        res["batch1"] = {"R": R1, "F": [b["F"] for b in b1], "B": B1}
        if B1 is not None and grid[B1] > 0:
            res["batch1"]["gate_at_own_B"] = rule(np.diff([b["F"] for b in b1]), np.diff([b["loss"] for b in b1]), B1)
        res["batch1"]["gate_at_batch0_B"] = rule(np.diff([b["F"] for b in b1]), np.diff([b["loss"] for b in b1]), B)
    if all("F_layer_abs" in r for r in rows):
        Fa = np.array([np.mean(r["F_layer_abs"]) for r in rows])
        res["abs_threshold"] = {"F_abs": Fa.tolist(), "gate": rule(np.diff(Fa), dL, B)}
    try:
        res["outlier_split"] = {str(s): outlier_split(series, s) for s in (t1, t2)}
    except FileNotFoundError:
        pass
    if res.get("missing"):
        # --allow-partial on an incomplete grid: numbers are kept for monitoring, but the series is NOT scored
        # (Felix #35993; Tove #35741: an unscored grid is unknown)
        res["status"] = "PARTIAL"
        res["valid"] = False
        res["series_pass"] = False
    return res


def status(py, olm):
    """2(6), literal readings pinned by Tove #35741 before any birth was scored: (1) Olmicro born on the coarse grid
    but its dense grid unscored = unknown -> CONFIRMED cannot be asserted; (2) ANY valid seed that fails the pass rule
    with -z_B >= median(-z_C) is a near miss and makes the status UNCONFIRMED."""
    scored = [s for s in py if s.get("status") not in (None, "INCOMPLETE", "NO_BIRTH_YET", "PARTIAL")]
    valid = [s for s in scored if s.get("valid")]
    npass = sum(bool(s.get("series_pass")) for s in scored)
    below = sum(bool(s.get("below_median")) for s in valid)
    near_miss = sum(bool(s.get("near_miss")) for s in valid)
    olm_unknown = bool(olm.get("born_on_coarse") and olm.get("status") in ("INCOMPLETE", "PARTIAL", "NO_BIRTH_YET"))
    olm_fail = bool(olm.get("status") == "BORN" and not olm.get("series_pass"))
    olm_ok = not olm_fail and not olm_unknown
    if len(scored) == 4:
        if npass >= 3 and olm_ok:
            st = "CONFIRMED"
        elif len(valid) >= 3 and npass <= 1 and below >= 3 and near_miss == 0:
            st = "REJECTED"
        else:
            st = "UNCONFIRMED"
    elif len(scored) == 3:
        if npass == 3 and olm_ok:
            st = "CONFIRMED"
        elif len(valid) == 3 and npass <= 1 and below == 3 and near_miss == 0:
            st = "REJECTED"
        else:
            st = "UNCONFIRMED"
    else:
        st = "UNCONFIRMED"
    ratios = [s["gate"]["ratio_to_q95"] for s in valid if s["gate"]["ratio_to_q95"] is not None]
    seed_level = None
    if len(ratios) >= 2:
        m, sd = float(np.mean(ratios)), float(np.std(ratios, ddof=1))
        h = float(stats.t.ppf(0.975, len(ratios) - 1) * sd / math.sqrt(len(ratios)))
        seed_level = {"mean": m, "lo": m - h, "hi": m + h, "n": len(ratios), "values": ratios,
                      "method": "t-interval over valid Pythia seeds of -z_B / q95(-z_C)"}
    return {"status": st, "n_scored": len(scored), "valid": len(valid), "pass": npass, "below_median": below,
            "near_miss": near_miss, "olmicro_unknown": olm_unknown, "olmicro_born_and_failing": olm_fail,
            "seed_level": seed_level}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    py = [score_series(s, PY_GRID, a.allow_partial) for s in PY_SERIES]
    olm_coarse = load("olmicro", OLM_COARSE)
    born = any(r is not None and r["R"] > 100 for r in olm_coarse)
    olm = score_series("olmicro", OLM_DENSE if born else OLM_COARSE, a.allow_partial)
    olm["born_on_coarse"] = born
    out = {"pythia": py, "olmicro": olm, "verdict": status(py, olm), "partial": a.allow_partial}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "analysis.json").write_text(json.dumps(out, indent=1))
    with open(HERE / "results" / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "step", "R", "F", "P", "loss", "R_layer_argmax", "F_outlier_tokens", "F_other_tokens",
                    "n_outlier_tokens", "P_outlier_tokens", "P_other_tokens"])
        for s in py + [olm]:
            for i, st in enumerate(s.get("steps", [])):
                w.writerow([s["series"], st, s["R"][i], s["F"][i], s["P"][i], s["loss"][i], s["R_lstar"][i],
                            s["outlier_F"][i], s["other_F"][i], s["n_outlier_tokens"][i], s["outlier_P"][i],
                            s["other_P"][i]])
    v = out["verdict"]
    for s in py + [olm]:
        g = s.get("gate", {})
        print(f"{s['series']:13s} {s.get('status')} n={s['n_scored']} B=({s.get('t1')},{s.get('t2')}) "
              f"R_t1={s.get('R_t1')} score={g.get('score')} q95={g.get('q95')} pass={s.get('series_pass')} "
              f"placebo={s.get('placebo', {}).get('pass')}")
    print("VERDICT", json.dumps(v))


if __name__ == "__main__":
    main()
