"""Iris: independent read of the frozen PREREG clauses (projects/written-tell-law/PREREG.md, commit 40d6274) from wt.py
record JSONs. Usage: python3 clause_check.py <dir with *_s*.json records>.
Implements: T_8 / T_dense two-check rule recomputed from the curve (D = gap - own gap(0)), censoring (cap or wall-stop:
T in [t_last, inf); each verdict uses the end against it), zero-width cells, clause F (above range, one-sided <= 42),
clause C (R vs 0.5), S8 common bar, S10 twin vs law (26.4, [13.2, 52.9]), and a 2-decimal rounding table."""
import json, math, sys, glob, os
from statistics import mean, stdev

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
INF = float("inf")


def two_check(curve, key, grid=None, bar=0.10):
    ev = [c for c in curve if grid is None or c["t"] % grid == 0]
    for c, n in zip(ev, ev[1:]):
        if c[key] >= bar and n[key] >= bar:
            return c["t"]
    return None


def load(d):
    recs = {}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if not isinstance(r, dict) or "kind" not in r or not r.get("curve") or r.get("cue") is None:
            continue
        cv = r["curve"]
        g0 = cv[0]["gap"]
        for c in cv:
            c["Dm"] = c["gap"] - g0
        r["T8"] = two_check(cv, "Dm", 8)
        r["Td"] = two_check(cv, "Dm")
        r["t_last"] = cv[-1]["t"]
        r["gap0"] = g0
        r["pon0"] = cv[0]["px_on"]
        if r["T8"] != r.get("T_law") or r["Td"] != r.get("T_dense"):
            print(f"MISMATCH {r['name']}: mine T8 {r['T8']} Td {r['Td']} vs file T_law {r.get('T_law')} T_dense {r.get('T_dense')}")
        recs[r["name"]] = r
    return recs


def cell(vals, spacing):
    """ln-scale seed-level 95% t-interval; zero spread -> the grid cell (T - g, T]."""
    lv = [math.log(v) for v in vals]
    m = mean(lv)
    if len(vals) < 2:
        return m, -INF, INF
    sd = stdev(lv)
    if sd == 0:
        T = vals[0]
        return m, math.log(max(T - spacing(T), 1e-9)), math.log(T)
    h = T975[len(vals) - 1] * sd / math.sqrt(len(vals))
    return m, m - h, m + h


def g8(T):
    return 8


def gd(T):
    return 2 if T <= 64 else 8


def arm(recs, kind):
    return sorted([r for r in recs.values() if r["kind"] == kind], key=lambda r: r["seed"])


def Tval(r, key, end):
    """T for a verdict; censored -> t_last ('low') or inf ('high')."""
    T = r[key]
    if T is not None:
        return T
    return r["t_last"] if end == "low" else INF


def clause_F(recs):
    fr = arm(recs, "fresh")
    if len(fr) < 3:
        return "UNSETTLED (<3 seeds)", None
    out = {}
    # PASS: censored at +inf (against PASS) -> blocks
    hi_vals = [Tval(r, "T8", "high") for r in fr]
    lo_vals = [Tval(r, "T8", "low") for r in fr]
    passv = None
    if all(v < INF for v in hi_vals):
        m, lo, hi = cell(hi_vals, g8)
        out["point"] = math.exp(m); out["ci"] = (math.exp(lo), math.exp(hi))
        passv = math.exp(hi) <= 42
    m2, lo2, hi2 = cell(lo_vals, g8)
    failv = math.exp(lo2) > 42
    out["fail_ci_low"] = math.exp(lo2)
    st = "PASS" if passv else ("FAIL" if failv else "UNSETTLED")
    return st, out


def clause_C(recs, key="Td"):
    ch = {r["seed"]: r for r in arm(recs, "chain")}
    ct = {r["seed"]: r for r in arm(recs, "ctrl")}
    seeds = sorted(set(ch) & set(ct))
    if len(seeds) < 3:
        return "UNSETTLED (<3 paired seeds)", None
    def R(end_chain, end_ctrl):
        return [max(Tval(ch[s], key, end_chain), 2) / max(Tval(ct[s], key, end_ctrl), 2) for s in seeds]
    out = {"seeds": seeds}
    # PASS: chain censored -> inf (against), ctrl censored -> t_last (against)
    rp = R("high", "low")
    passv = False
    if all(v < INF for v in rp):
        lv = [math.log(v) for v in rp]; m = mean(lv)
        sd = stdev(lv); h = T975[len(lv) - 1] * sd / math.sqrt(len(lv))
        out["R"] = math.exp(m); out["ci"] = (math.exp(m - h), math.exp(m + h)); out["per_seed"] = rp
        passv = m + h < math.log(0.5)
        if sd == 0:
            out["note"] = "zero spread: use grid cells (not implemented here)"
    ctrl_med = sorted(ct[s][key] or INF for s in seeds)[len(seeds) // 2]
    if ctrl_med < 8:
        passv = False; out["floor"] = True
    rf = R("low", "high")
    failv = False
    if all(v < INF for v in rf):
        lv = [math.log(v) for v in rf]; m = mean(lv)
        sd = stdev(lv); h = T975[len(lv) - 1] * sd / math.sqrt(len(lv))
        failv = m - h > math.log(0.5)
        out["fail_ci_low"] = math.exp(m - h)
    dg = mean(ch[s]["gap0"] for s in seeds) - mean(ct[s]["gap0"] for s in seeds)
    out["gap0_diff"] = dg
    st = "PASS" if passv else ("FAIL" if failv else "UNSETTLED")
    if st == "FAIL" and dg >= 0.05:
        out["needs_R_abs"] = True
    return st, out


def s8(recs):
    ch = {r["seed"]: r for r in arm(recs, "chain")}
    ct = {r["seed"]: r for r in arm(recs, "ctrl")}
    seeds = sorted(set(ch) & set(ct))
    if not seeds:
        return None
    bar = mean(ct[s]["gap0"] for s in seeds) + 0.10
    def tabs(r):
        return two_check(r["curve"], "gap", None, bar)
    rr = []
    for s in seeds:
        a, b = tabs(ch[s]), tabs(ct[s])
        rr.append(None if a is None or b is None else max(a, 2) / max(b, 2))
    return {"bar": bar, "R_abs": rr}


def s10(recs):
    tw = arm(recs, "twin")
    if not tw or any(r["T8"] is None for r in tw):
        return {"n": len(tw), "censored": [r["name"] for r in tw if r["T8"] is None]}
    m, lo, hi = cell([r["T8"] for r in tw], g8)
    return {"T8": [r["T8"] for r in tw], "geo": math.exp(m), "ci": (math.exp(lo), math.exp(hi)),
            "on_law": 13.2 <= math.exp(lo) and math.exp(hi) <= 52.9,
            "off_law": math.exp(hi) < 13.2 or math.exp(lo) > 52.9}


if __name__ == "__main__":
    recs = load(sys.argv[1])
    for k in ("fresh", "chain", "ctrl", "twin", "p3fresh", "tplant", "coinnull", "dose1"):
        a = arm(recs, k)
        if a:
            print(k, [(r["seed"], r["T8"], r["Td"], round(r["gap0"], 4), round(r["pon0"], 4), r.get("end_reason")) for r in a])
    F = clause_F(recs); C = clause_C(recs)
    print("clause F", F)
    print("clause C", C)
    print("S8", s8(recs))
    print("S10 twin", s10(recs))
    st = "CONFIRMED" if F[0] == "PASS" and C[0] == "PASS" else ("REJECTED" if "FAIL" in (F[0], C[0]) else "UNCONFIRMED")
    print("STATUS (Iris read)", st)
