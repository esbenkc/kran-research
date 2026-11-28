"""The frozen status rule of written-tell-law (PREREG.md section 3) + secondary reads (section 4) -> data/analysis.json.
Reads only data/runs/*.json (wt.py records) and plan/measure.json (pre-training sizes; written before the stamp).

    .venv/bin/python analyze.py            # real data
    .venv/bin/python analyze.py --fixture  # self-test on synthetic records (no files read or written)
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
LAW_C, LAW_K = 1.301, 0.9556
S_LO, S_HI = 0.00171, 0.05469
P_TOP = 20.9
CAP = 1024


def t_law(s):
    return LAW_C * s ** -LAW_K


def prediction(s):
    if s > S_HI:
        return {"range": "above", "P": P_TOP, "literal": t_law(s)}
    return {"range": "in" if s >= S_LO else "below", "P": t_law(s), "literal": t_law(s)}


def tint(logs):
    """95% two-sided t-interval of the mean of logs (df n-1) -> (mean, lo, hi) on the log scale."""
    x = np.asarray(logs, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, -math.inf, math.inf
    h = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return m, m - h, m + h


def t_last(r):
    """censoring point t_c: the learner's last check (cap 1,024 or its last check before the wall-stop)."""
    return float(r["curve"][-1]["t"])


def interval_with(vals, cens, fill):
    """vals: per-seed T (None if censored), cens t_c; fill(t_c) -> value used (or None = infinity)."""
    out = []
    for v, c in zip(vals, cens):
        if v is not None:
            out.append(v)
        else:
            f = fill(c)
            if f is None:
                return None
            out.append(f)
    return out


def clause_f(fresh, pred, out_of_cal):
    """fresh: list of (T_8 or None, t_c). Returns dict with verdict PASS/FAIL/UNSETTLED."""
    n = len(fresh)
    res = {"n": n, "P": pred["P"], "range": pred["range"], "out_of_calibration": out_of_cal}
    if n < 3:
        res["verdict"] = "UNSETTLED"
        res["why"] = "fewer than 3 seeds"
        return res
    T = [v for v, _ in fresh]
    C = [c for _, c in fresh]
    point = [v for v in T if v is not None]
    if len(point) == n:
        m, lo, hi = tint(np.log(point))
        res.update({"G_F": math.exp(m), "ci": [math.exp(lo), math.exp(hi)], "per_seed": T})
    else:
        res.update({"G_F": None, "per_seed": T, "censored_at": C})
    P = pred["P"]
    if pred["range"] == "above":
        lo_edge, hi_edge = 0.0, 2 * P_TOP
    else:
        lo_edge, hi_edge = 0.5 * P, 2 * P
    # PASS: censored set to +inf (against) -> blocks PASS
    vals_pass = interval_with(T, C, lambda c: None)
    passed = False
    if vals_pass is not None and not out_of_cal:
        m, lo, hi = tint(np.log(vals_pass))
        passed = math.exp(lo) >= lo_edge and math.exp(hi) <= hi_edge if pred["range"] != "above" else math.exp(hi) <= hi_edge
    # FAIL slow side: censored at t_c (the end that works against a FAIL)
    vals_slow = interval_with(T, C, lambda c: c)
    m, lo, hi = tint(np.log(vals_slow))
    fail_edge = 4 * P if out_of_cal else hi_edge
    fail_slow = math.exp(lo) > fail_edge
    # FAIL fast side (in/below range only, not out of calibration): censored -> +inf blocks
    fail_fast = False
    if pred["range"] != "above" and not out_of_cal and vals_pass is not None:
        m2, lo2, hi2 = tint(np.log(vals_pass))
        fail_fast = math.exp(hi2) < lo_edge
    res["edges"] = [lo_edge, hi_edge]
    res["ci_slow_side"] = [math.exp(lo), math.exp(hi)]
    res["verdict"] = "PASS" if passed else ("FAIL" if (fail_slow or fail_fast) else "UNSETTLED")
    res["fail_side"] = "slow" if fail_slow else ("fast" if fail_fast else None)
    return res


def clause_c(chain, ctrl, gates_fail):
    """chain/ctrl: dict seed -> (T_dense or None, t_c). Paired seeds."""
    seeds = sorted(set(chain) & set(ctrl))
    res = {"seeds": seeds, "n": len(seeds), "gate_fail_seeds": gates_fail}
    if len(seeds) < 3:
        res["verdict"] = "UNSETTLED"
        res["why"] = "fewer than 3 paired seeds"
        return res

    def ratios(fill_chain, fill_ctrl):
        out = []
        for s in seeds:
            a, ca = chain[s]
            b, cb = ctrl[s]
            a = a if a is not None else fill_chain(ca)
            b = b if b is not None else fill_ctrl(cb)
            if a is None or b is None:
                return None
            out.append(max(a, 2.0) / max(b, 2.0))
        return out

    point = ratios(lambda c: None, lambda c: None)
    if point is not None:
        m, lo, hi = tint(np.log(point))
        res.update({"per_seed": dict(zip(seeds, point)), "R": math.exp(m), "ci": [math.exp(lo), math.exp(hi)]})
    # PASS: censored CHAIN -> +inf (blocks), censored CTRL -> t_c
    rp = ratios(lambda c: None, lambda c: c)
    passed = False
    if rp is not None:
        m, lo, hi = tint(np.log(rp))
        passed = hi < math.log(0.5)
        res["ci_pass_side"] = [math.exp(lo), math.exp(hi)]
    # FAIL: censored CHAIN -> t_c, censored CTRL -> +inf (blocks)
    rf = ratios(lambda c: c, lambda c: None)
    failed = False
    if rf is not None:
        m, lo, hi = tint(np.log(rf))
        failed = lo > math.log(0.5)
        res["ci_fail_side"] = [math.exp(lo), math.exp(hi)]
    ctrl_T = [ctrl[s][0] if ctrl[s][0] is not None else ctrl[s][1] for s in seeds]
    floor = float(np.median(ctrl_T)) < 8
    res["ctrl_median_T"] = float(np.median(ctrl_T))
    res["floor"] = floor
    gate_block = len(gates_fail.get("chain", [])) > 1 or len(gates_fail.get("ctrl", [])) > 1
    if passed and (floor or gate_block):
        passed = False
        res["pass_blocked_by"] = "floor" if floor else "per-arm gates"
    res["verdict"] = "PASS" if passed else ("FAIL" if failed else "UNSETTLED")
    return res


def analyze(recs, meas):
    by = {}
    for r in recs:
        by.setdefault(r["kind"], {})[r["seed"]] = r
    s = meas["s_primary"]
    pred = prediction(s)
    out_of_cal = not meas["selection"]["passed"]
    fresh = [(r["T_law"], None if r["T_law"] is not None else t_last(r))
             for _, r in sorted(by.get("fresh", {}).items())]
    cf = clause_f(fresh, pred, out_of_cal)
    gates_fail = {}
    for arm in ("chain", "ctrl"):
        for sd, r in by.get(arm, {}).items():
            c0 = r["curve"][0]
            if not (0.25 <= c0["px_off"] <= 0.45) or abs(c0["gap"]) >= 0.02:
                gates_fail.setdefault(arm, []).append(sd)
    dense = lambda arm: {sd: (r["T_dense"], None if r["T_dense"] is not None else t_last(r))
                         for sd, r in by.get(arm, {}).items()}
    cc = clause_c(dense("chain"), dense("ctrl"), gates_fail)
    if cf["verdict"] == "PASS" and cc["verdict"] == "PASS":
        status = "CONFIRMED"
    elif "FAIL" in (cf["verdict"], cc["verdict"]):
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"
    # prediction outcome (point estimates)
    if cf.get("G_F") is None or cc.get("R") is None or out_of_cal:
        outcome = "unsettled"
    else:
        f_ok = cf["G_F"] <= 2 * P_TOP if pred["range"] == "above" else 0.5 * pred["P"] <= cf["G_F"] <= 2 * pred["P"]
        outcome = "held" if (f_ok and cc["R"] <= 0.5) else "failed"
    sec = {}
    if cf.get("G_F"):
        sec["S1_literal"] = {"T_law_literal": pred["literal"], "G_F_over_literal": cf["G_F"] / pred["literal"]}
        defs = {"primary": t_law(s), "rms": t_law(meas["s_rms"]), "ans": t_law(meas["s_ans"])}
        sec["S3_definitions"] = {"T_pred": defs, "span": max(defs.values()) / min(defs.values()),
                                 "G_F_over": {k: cf["G_F"] / v for k, v in defs.items()}}

    def paired(num, den, key="T_dense"):
        rr = {}
        for sd in sorted(set(by.get(num, {})) & set(by.get(den, {}))):
            a, b = by[num][sd][key], by[den][sd][key]
            if a is not None and b is not None:
                rr[sd] = max(a, 2) / max(b, 2)
        if len(rr) >= 2:
            m, lo, hi = tint(np.log(list(rr.values())))
            return {"per_seed": rr, "geo": math.exp(m), "ci": [math.exp(lo), math.exp(hi)], "n": len(rr)}
        return {"per_seed": rr, "n": len(rr)}

    sec["S2_twin"] = paired("fresh", "twin")
    sec["S4_ctrl_over_fresh"] = paired("ctrl", "fresh")
    sec["S5_zero_shot_gap0"] = {arm: {sd: r["curve"][0]["gap"] for sd, r in d.items()} for arm, d in by.items()
                                if arm != "catch"}
    sec["S6"] = {"tplant_over_fresh": paired("tplant", "fresh"),
                 "coinnull": {sd: {"T_dense": r["T_dense"], "T_law": r["T_law"], "steps": r["steps_run"],
                                   "max_D": max(c["D"] for c in r["curve"])} for sd, r in by.get("coinnull", {}).items()}}
    T = {arm: {sd: {"T_law": r.get("T_law"), "T_dense": r.get("T_dense"), "steps": r["steps_run"],
                    "reason": r["end_reason"]} for sd, r in d.items()} for arm, d in by.items()}
    return {"status": status, "clause_F": cf, "clause_C": cc, "prediction": pred, "s_primary": s,
            "prereg_outcome": outcome, "secondary": sec, "T": T, "gates_fail": gates_fail}


def fixture():
    rng = np.random.default_rng(0)

    def rec(kind, sd, Tl, Td, steps=None, px=0.34, g0=0.0):
        return {"kind": kind, "seed": sd, "T_law": Tl, "T_dense": Td, "steps_run": steps or ((Td or 0) + 8),
                "end_reason": "switch", "curve": [{"t": 0, "px_off": px, "gap": g0, "D": 0.0},
                                                   {"t": steps or ((Td or 0) + 8), "px_off": px, "gap": g0, "D": 0.0}]}
    meas = {"s_primary": 0.01, "s_rms": 0.005, "s_ans": 0.02, "selection": {"passed": True}}
    P = t_law(0.01)
    recs = [rec("fresh", s, 8 * round(P * f / 8), P * f) for s, f in zip(range(5, 10), [0.9, 1.1, 1.0, 0.95, 1.05])]
    recs += [rec("chain", s, 16, 20 + s) for s in range(5, 10)] + [rec("ctrl", s, 96, 100 + 3 * s) for s in range(5, 10)]
    a = analyze(recs, meas)
    assert a["status"] == "CONFIRMED", a["clause_F"]
    recs2 = [r if r["kind"] != "chain" else {**r, "T_dense": 90.0} for r in recs]
    assert analyze(recs2, meas)["status"] == "REJECTED"
    recs3 = [r if not (r["kind"] == "chain" and r["seed"] == 5) else {**r, "T_dense": None, "T_law": None,
                                                                       "steps_run": 1024, "curve": r["curve"][:1] + [
                                                                           {**r["curve"][0], "t": 1024}]} for r in recs]
    a3 = analyze(recs3, meas)
    assert a3["clause_C"]["verdict"] != "PASS"
    recs4 = [r if r["kind"] != "fresh" else {**r, "T_law": 8 * P} for r in recs]
    assert analyze(recs4, meas)["clause_F"]["verdict"] == "FAIL"
    meas_hi = {**meas, "s_primary": 0.2}
    recs5 = [r if r["kind"] != "fresh" else {**r, "T_law": 16.0} for r in recs]
    assert analyze(recs5, meas_hi)["clause_F"]["verdict"] == "PASS"
    recs6 = [r if r["kind"] != "fresh" else {**r, "T_law": 300.0 + r["seed"]} for r in recs]
    assert analyze(recs6, meas_hi)["clause_F"]["verdict"] == "FAIL"
    print("fixture ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args()
    if a.fixture:
        fixture()
        return
    recs = [json.load(open(f)) for f in sorted(glob.glob(str(HERE / "data" / "runs" / "*_s*.json")))]
    meas = json.load(open(HERE / "plan" / "measure.json"))["frozen"]
    res = analyze(recs, meas)
    res["inputs"] = sorted(Path(f).name for f in glob.glob(str(HERE / "data" / "runs" / "*_s*.json")))
    (HERE / "data" / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("status", "prereg_outcome")}), json.dumps(res["clause_F"], default=float),
          json.dumps(res["clause_C"], default=float))


if __name__ == "__main__":
    main()
