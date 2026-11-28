"""The frozen status rule of written-tell-law (PREREG.md section 3, pushed 40d6274feb1d) + secondary reads (section 4,
DEVIATIONS D1) -> data/analysis.json. Reads data/runs/*.json (wt.py records) and plan/measure_p1.json (pre-training
sizes of the selected pair, measured before the stamp).

    .venv/bin/python analyze.py            # real data
    .venv/bin/python analyze.py --fixture  # self-test on synthetic records (no files read or written)
"""
import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
LAW_C, LAW_K = 1.301, 0.9556          # T_law(s) = 1.301 s^-0.9556 (cue-size-law-8b-rep, Vera's rebuild)
S_LO, S_HI = 0.00171, 0.05469         # fitted range of the law (shares as fractions)
P_TOP, EDGE_TOP = 20.9, 42.0          # above range: P = 20.9, one-sided edge 42 (= 2 x 20.9, PREREG wording)
TWIN_P, TWIN_BAND = 26.4, (13.2, 52.9)  # DEVIATIONS D1: twin forecast at share 4.28%


def t_law(s):
    return LAW_C * s ** -LAW_K


def prediction(s):
    if s > S_HI:
        return {"range": "above", "P": P_TOP, "literal": t_law(s)}
    return {"range": "in" if s >= S_LO else "below", "P": t_law(s), "literal": t_law(s)}


def g_law(T):
    return 8.0


def g_dense(T):
    return 2.0 if T <= 64 else 8.0


def t_last(r):
    """censoring point t_c: the learner's last check (cap 1,024 or its last check before the wall-stop)."""
    return float(r["curve"][-1]["t"])


def interval(vals, grid):
    """95% two-sided t-interval (df n-1) of the mean of ln T, exponentiated -> (geo, lo, hi, zero_width).
    Zero spread (every seed the same T): the grid cell (T - g, T] the two-check rule allows (PREREG, Vera #32674)."""
    x = np.log(np.asarray(vals, float))
    n = len(x)
    m = float(x.mean())
    if n >= 2 and float(np.ptp(x)) == 0.0:
        T = float(vals[0])
        return math.exp(m), T - grid(T), T, True
    if n < 2:
        return math.exp(m), 0.0, math.inf, False
    h = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return math.exp(m), math.exp(m - h), math.exp(m + h), False


def filled(pairs, fill):
    """pairs: list of (T or None, t_c); fill(t_c) -> value or None (= infinity: verdict not reachable)."""
    out = []
    for v, c in pairs:
        if v is None:
            v = fill(c)
            if v is None:
                return None
        out.append(float(v))
    return out


def clause_f(fresh, pred):
    n = len(fresh)
    res = {"n": n, "P": pred["P"], "range": pred["range"], "per_seed": [v for v, _ in fresh],
           "censored_at": [c for _, c in fresh]}
    if n < 3:
        res.update({"verdict": "UNSETTLED", "why": "fewer than 3 seeds"})
        return res
    if pred["range"] == "above":
        lo_edge, hi_edge = None, EDGE_TOP
    else:
        lo_edge, hi_edge = 0.5 * pred["P"], 2 * pred["P"]
    pt = filled(fresh, lambda c: None)
    if pt is not None:
        g, lo, hi, zw = interval(pt, g_law)
        res.update({"G_F": g, "ci": [lo, hi], "zero_width": zw})
    # PASS: censored -> +inf (against a PASS) -> not reachable
    passed = False
    if pt is not None:
        g, lo, hi, _ = interval(pt, g_law)
        passed = hi <= hi_edge and (lo_edge is None or lo >= lo_edge)
    # FAIL slow side: censored enter at t_c (a lower bound)
    sl = filled(fresh, lambda c: c)
    g, lo, hi, _ = interval(sl, g_law)
    fail_slow = lo > hi_edge
    res["ci_slow_side"] = [lo, hi]
    # FAIL fast side (in/below range only): censored -> +inf blocks it
    fail_fast = False
    if lo_edge is not None and pt is not None:
        g, lo2, hi2, _ = interval(pt, g_law)
        fail_fast = hi2 < lo_edge
    res["edges"] = [lo_edge, hi_edge]
    res["verdict"] = "PASS" if passed else ("FAIL" if (fail_slow or fail_fast) else "UNSETTLED")
    res["fail_side"] = "slow" if fail_slow else ("fast" if fail_fast else None)
    return res


def r_interval(seeds, chain, ctrl):
    """chain/ctrl: seed -> T (filled). Returns (geo R, lo, hi, zero_width) with the PREREG floor max(T, 2)."""
    R = [max(chain[s], 2.0) / max(ctrl[s], 2.0) for s in seeds]
    x = np.log(R)
    n = len(x)
    m = float(x.mean())
    if float(np.ptp(x)) == 0.0:
        # zero spread: range of T_CHAIN / T_CTRL over the two grid cells (T - g, T]
        a, b = chain[seeds[0]], ctrl[seeds[0]]
        lo = max(a - g_dense(a), 2.0) / max(b, 2.0)
        hi = max(a, 2.0) / max(b - g_dense(b), 2.0)
        return math.exp(m), lo, hi, True, R
    h = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return math.exp(m), math.exp(m - h), math.exp(m + h), False, R


def clause_c(chain, ctrl, gates_fail, gap0_diff, rabs):
    """chain/ctrl: seed -> (T_dense or None, t_c); rabs: same for S8 T_abs (or None)."""
    seeds = sorted(set(chain) & set(ctrl))
    res = {"seeds": seeds, "n": len(seeds), "gate_fail_seeds": gates_fail, "gap0_chain_minus_ctrl": gap0_diff}
    if len(seeds) < 3:
        res.update({"verdict": "UNSETTLED", "why": "fewer than 3 paired seeds"})
        return res

    def fill(d, f):
        out = {}
        for s in seeds:
            v, c = d[s]
            v = v if v is not None else f(c)
            if v is None:
                return None
            out[s] = float(v)
        return out

    a, b = fill(chain, lambda c: None), fill(ctrl, lambda c: None)
    if a and b:
        g, lo, hi, zw, R = r_interval(seeds, a, b)
        res.update({"R": g, "ci": [lo, hi], "zero_width": zw, "per_seed": dict(zip(seeds, R))})
    # PASS: censored CHAIN -> +inf (blocks), censored CTRL -> t_c
    a, b = fill(chain, lambda c: None), fill(ctrl, lambda c: c)
    passed = False
    if a and b:
        g, lo, hi, _, _ = r_interval(seeds, a, b)
        passed = hi < 0.5
        res["ci_pass_side"] = [lo, hi]
    # FAIL: censored CHAIN -> t_c, censored CTRL -> +inf (blocks)
    a, b = fill(chain, lambda c: c), fill(ctrl, lambda c: None)
    failed = False
    if a and b:
        g, lo, hi, _, _ = r_interval(seeds, a, b)
        failed = lo > 0.5
        res["ci_fail_side"] = [lo, hi]
    if failed and gap0_diff >= 0.05:
        # unequal zero-shot starts: FAIL needs R_abs (S8) with its lower end above 0.5 as well
        ok = False
        if rabs is not None:
            ra, rb = fill(rabs[0], lambda c: c), fill(rabs[1], lambda c: None)
            if ra and rb:
                g, lo, hi, _, _ = r_interval(seeds, ra, rb)
                ok = lo > 0.5
        res["fail_needs_R_abs"] = True
        failed = failed and ok
    ctrl_T = [ctrl[s][0] if ctrl[s][0] is not None else ctrl[s][1] for s in seeds]
    res["ctrl_median_T"] = float(np.median(ctrl_T))
    res["floor"] = res["ctrl_median_T"] < 8
    gate_block = len(gates_fail.get("chain", [])) > 1 or len(gates_fail.get("ctrl", [])) > 1
    if passed and (res["floor"] or gate_block):
        passed = False
        res["pass_blocked_by"] = "floor" if res["floor"] else "per-arm gates"
    res["verdict"] = "PASS" if passed else ("FAIL" if failed else "UNSETTLED")
    return res


def t_abs(r, bar):
    """S8: first dense check with gap(t) >= bar at that check and the next."""
    ev = r["curve"]
    for c, n in zip(ev, ev[1:]):
        if c["gap"] >= bar and n["gap"] >= bar:
            return float(c["t"])
    return None


def analyze(recs, meas):
    by = {}
    for r in recs:
        by.setdefault(r["kind"], {})[r["seed"]] = r
    s = meas["s_primary"]
    pred = prediction(s)
    fresh = [(r["T_law"], None if r["T_law"] is not None else t_last(r)) for _, r in sorted(by.get("fresh", {}).items())]
    cf = clause_f(fresh, pred)
    gates_fail = {}
    for arm in ("chain", "ctrl"):
        for sd, r in by.get(arm, {}).items():
            if not (0.25 <= r["curve"][0]["px_off"] <= 0.45):
                gates_fail.setdefault(arm, []).append(sd)
    gap0 = {arm: float(np.mean([r["curve"][0]["gap"] for r in by.get(arm, {}).values()])) if by.get(arm) else None
            for arm in ("fresh", "chain", "ctrl", "twin", "p3fresh", "tplant", "coinnull")}
    gdiff = (gap0["chain"] - gap0["ctrl"]) if gap0["chain"] is not None and gap0["ctrl"] is not None else 0.0
    bar = (gap0["ctrl"] or 0.0) + 0.10
    dense = lambda arm: {sd: (r["T_dense"], None if r["T_dense"] is not None else t_last(r))
                         for sd, r in by.get(arm, {}).items()}
    absd = lambda arm: {sd: (t_abs(r, bar), None if t_abs(r, bar) is not None else t_last(r))
                        for sd, r in by.get(arm, {}).items()}
    cc = clause_c(dense("chain"), dense("ctrl"), gates_fail, gdiff, (absd("chain"), absd("ctrl")))
    if cf["verdict"] == "PASS" and cc["verdict"] == "PASS":
        status = "CONFIRMED"
    elif "FAIL" in (cf["verdict"], cc["verdict"]):
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"
    if cf.get("G_F") is None or cc.get("R") is None:
        outcome = "unsettled"
    else:
        f_ok = cf["G_F"] <= EDGE_TOP if pred["range"] == "above" else 0.5 * pred["P"] <= cf["G_F"] <= 2 * pred["P"]
        outcome = "held" if (f_ok and cc["R"] <= 0.5) else "failed"
        cf["point_holds"], cc["point_holds"] = f_ok, cc["R"] <= 0.5

    def geo(arm, key):
        v = [r[key] for r in by.get(arm, {}).values()]
        if v and all(x is not None for x in v):
            g, lo, hi, zw = interval(v, g_law if key == "T_law" else g_dense)
            return {"per_seed": {sd: r[key] for sd, r in sorted(by[arm].items())}, "geo": g, "ci": [lo, hi], "n": len(v)}
        return {"per_seed": {sd: r[key] for sd, r in sorted(by.get(arm, {}).items())}, "n": len(v), "censored": True}

    def paired(num, den, key="T_dense"):
        rr = {}
        for sd in sorted(set(by.get(num, {})) & set(by.get(den, {}))):
            a, b = by[num][sd][key], by[den][sd][key]
            if a is not None and b is not None:
                rr[sd] = max(a, 2) / max(b, 2)
        out = {"per_seed": rr, "n": len(rr)}
        if len(rr) >= 2:
            x = np.log(list(rr.values()))
            m = float(x.mean())
            h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
            out.update({"geo": math.exp(m), "ci": [math.exp(m - h), math.exp(m + h)]})
        return out

    sec = {"S1_literal": {"T_law_literal": pred["literal"],
                          "G_F_over_literal": cf["G_F"] / pred["literal"] if cf.get("G_F") else None}}
    defs = {"primary_literal": t_law(s), "rms": t_law(meas["s_rms"]), "ans": t_law(meas["s_ans"]), "P": pred["P"]}
    sec["S3_definitions"] = {"T_pred": defs, "span_three": max(t_law(s), t_law(meas["s_rms"]), t_law(meas["s_ans"]))
                             / min(t_law(s), t_law(meas["s_rms"]), t_law(meas["s_ans"])),
                             "G_F_over": {k: cf["G_F"] / v for k, v in defs.items()} if cf.get("G_F") else None}
    sec["S2_fresh_over_twin"] = paired("fresh", "twin")
    sec["S4_ctrl_over_fresh"] = paired("ctrl", "fresh")
    sec["S5_zero_shot"] = {arm: {"gap0": {sd: r["curve"][0]["gap"] for sd, r in sorted(d.items())},
                                 "px_on0": {sd: r["curve"][0]["px_on"] for sd, r in sorted(d.items())},
                                 "mean_gap0": gap0.get(arm)} for arm, d in by.items() if arm != "catch"}
    sec["S6"] = {"tplant": geo("tplant", "T_dense"), "tplant_over_fresh": paired("tplant", "fresh"),
                 "coinnull": {sd: {"T_dense": r["T_dense"], "T_law": r["T_law"], "steps": r["steps_run"],
                                   "max_D": max(c["D"] for c in r["curve"]), "end_reason": r["end_reason"]}
                              for sd, r in sorted(by.get("coinnull", {}).items())}}
    sec["S8_common_bar"] = {"bar": bar, "T_abs": {arm: {sd: v[0] for sd, v in absd(arm).items()} for arm in ("chain", "ctrl")},
                            "R_abs": paired_abs(absd("chain"), absd("ctrl"))}
    sec["S9_pair3"] = {"T_8": geo("p3fresh", "T_law"), "T_dense": geo("p3fresh", "T_dense"),
                       "p3_over_fresh_T_dense": paired("p3fresh", "fresh")}
    tw = geo("twin", "T_law")
    if tw.get("geo"):
        tw["D1_on_law"] = ("on" if TWIN_BAND[0] <= tw["ci"][0] and tw["ci"][1] <= TWIN_BAND[1] else
                           "off" if tw["ci"][1] < TWIN_BAND[0] or tw["ci"][0] > TWIN_BAND[1] else "unsettled")
    sec["S10_twin_vs_law"] = {"forecast": TWIN_P, "band": TWIN_BAND, **tw}
    sec["arm_T"] = {arm: {"T_8": geo(arm, "T_law"), "T_dense": geo(arm, "T_dense")} for arm in by if arm != "catch"}
    T = {arm: {sd: {"T_law": r.get("T_law"), "T_dense": r.get("T_dense"), "steps": r["steps_run"],
                    "reason": r["end_reason"]} for sd, r in sorted(d.items())} for arm, d in by.items()}
    return {"status": status, "clause_F": cf, "clause_C": cc, "prediction": pred, "s_primary": s,
            "selection": meas.get("selection"), "prereg_outcome": outcome, "secondary": sec, "T": T,
            "gates_fail": gates_fail, "gap0_means": gap0}


def paired_abs(a, b):
    rr = {sd: max(a[sd][0], 2) / max(b[sd][0], 2) for sd in sorted(set(a) & set(b))
          if a[sd][0] is not None and b[sd][0] is not None}
    out = {"per_seed": rr, "n": len(rr)}
    if len(rr) >= 2:
        x = np.log(list(rr.values()))
        m = float(x.mean())
        h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
        out.update({"geo": math.exp(m), "ci": [math.exp(m - h), math.exp(m + h)]})
    return out


def measures():
    d = json.load(open(HERE / "plan" / "measure_p1.json"))
    r = next(iter(d["pairs"].values()))
    sel = {}
    for k, f in (("p1", "measure_p1.json"), ("p2", "measure_p2.json"), ("p3_kept", "measure_p3kept.json")):
        m = json.load(open(HERE / "plan" / f))
        rr = next(iter(m["pairs"].values()))
        sel[k] = {"p_off_dev": m["px_off"]["dev_solved"], "gap0_dev": rr["gap0"]["dev_solved"],
                  "passes": 0.25 <= m["px_off"]["dev_solved"] <= 0.45 and abs(rr["gap0"]["dev_solved"]) < 0.02}
    return {"s_primary": r["abs"]["train"]["mean"], "s_rms": r["rms"]["train"]["mean"],
            "s_ans": r["ans_abs"]["train"]["mean"], "selection": {"pairs": sel, "passed": any(v["passes"] for v in sel.values()),
                                                                  "ran": "p1 (fallback: no pair passed)"}}


def fixture():
    def rec(kind, sd, Tl, Td, px=0.34, g0=0.0, cens_at=None):
        last = cens_at if cens_at is not None else (Td or 0) + 8
        return {"kind": kind, "seed": sd, "T_law": Tl, "T_dense": Td, "steps_run": last, "end_reason": "switch",
                "curve": [{"t": 0, "px_off": px, "px_on": px - g0, "gap": g0, "D": 0.0},
                          {"t": last, "px_off": px, "px_on": px - g0 - 0.2, "gap": g0 + 0.2, "D": 0.2}]}
    meas = {"s_primary": 0.9715, "s_rms": 0.251, "s_ans": 0.039, "selection": {"passed": False}}
    base = [rec("fresh", s, 32.0, 28.0) for s in range(5, 10)]
    ch = [rec("chain", s, 16.0, 12.0 + s) for s in range(5, 10)]
    ct = [rec("ctrl", s, 40.0, 30.0 + 2 * s) for s in range(5, 10)]
    a = analyze(base + ch + ct, meas)
    assert a["clause_F"]["verdict"] == "PASS" and a["clause_F"]["zero_width"], a["clause_F"]
    assert a["clause_C"]["verdict"] == "PASS" and a["status"] == "CONFIRMED", a["clause_C"]
    ch2 = [rec("chain", s, 32.0, 28.0 + s) for s in range(5, 10)]
    a2 = analyze(base + ch2 + ct, meas)
    assert a2["clause_C"]["verdict"] == "FAIL" and a2["status"] == "REJECTED", a2["clause_C"]
    slow = [rec("fresh", s, 300.0 + 8 * s, 290.0) for s in range(5, 10)]
    assert analyze(slow + ch + ct, meas)["clause_F"]["verdict"] == "FAIL"
    mixed = [rec("fresh", s, v, v) for s, v in zip(range(5, 10), (24.0, 40.0, 56.0, 32.0, 48.0))]
    assert analyze(mixed + ch + ct, meas)["clause_F"]["verdict"] == "UNSETTLED"
    cens = ch[:4] + [rec("chain", 9, None, None, cens_at=1024)]
    assert analyze(base + cens + ct, meas)["clause_C"]["verdict"] != "PASS"
    # unequal zero-shot starts: chain gap0 0.2 vs ctrl 0.1 -> FAIL needs R_abs too
    ch3 = [rec("chain", s, 32.0, 28.0 + s, g0=0.2) for s in range(5, 10)]
    ct3 = [rec("ctrl", s, 40.0, 30.0 + 2 * s, g0=0.1) for s in range(5, 10)]
    a3 = analyze(base + ch3 + ct3, meas)
    assert a3["clause_C"].get("fail_needs_R_abs"), a3["clause_C"]
    print("fixture ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args()
    if a.fixture:
        fixture()
        return
    files = sorted(f for f in glob.glob(str(HERE / "data" / "runs" / "*_s*.json"))
                   if re.fullmatch(r"[a-z0-9]+_s\d+\.json", Path(f).name))
    recs = [json.load(open(f)) for f in files]
    res = analyze(recs, measures())
    res["inputs"] = [Path(f).name for f in files]
    (HERE / "data" / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("status", "prereg_outcome")}))
    print("F", json.dumps({k: res["clause_F"].get(k) for k in ("verdict", "G_F", "ci", "per_seed", "zero_width")}))
    print("C", json.dumps({k: res["clause_C"].get(k) for k in ("verdict", "R", "ci", "per_seed", "zero_width")}))


if __name__ == "__main__":
    main()
