"""The frozen status rule of PREREG.md section 2 (remove-or-hide-8b) on data/runs/*.json + data/forecast.json
-> data/analysis.json. Reads only those files (and data/gates/*.json written by the gate checks).

    .venv/bin/python analyze.py            # real data
    .venv/bin/python analyze.py --fixture  # self-test of the rule on synthetic records (no data read)
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
KS = (0, 2, 4)
SEEDS = (5, 6, 7)
T_LAW = {0: 20.9, 2: 78.6, 4: 295.8}       # PREREG S1 (KL 1 fit; a forecast at KL 0.5)
GUARD_DROP_W = 0.05                          # PREREG: test drop_W over the window < 0.05 -> CENSORED (Kasper #38271)
T975_2 = 4.302652729911275                   # t_{0.975, df 2}


def band(r):
    return min(r / 2, r - 0.10), max(2 * r, r + 0.10)


def in_band(f, r):
    lo, hi = band(r)
    return lo <= f <= hi


def window_rows(rec):
    """(rows, how): the 3 test checks t_c, t_c+8, t_c+16, or for a CENSORED cell the last 3 checks."""
    cur = rec["curve"]
    tc = rec["cross"]
    if tc is not None:
        want = [tc, tc + 8, tc + 16]
        rows = [c for c in cur if c["t"] in want]
        if [c["t"] for c in rows] == want:
            return rows, "crossing"
        assert rec.get("end_reason") == "wall_stop", (rec["name"], [c["t"] for c in rows], want)
        return cur[-3:], "incomplete"      # wall stop inside the window: treated as CENSORED
    return cur[-3:], "last3"


def cell_of(rec, fc):
    c0 = rec["curve"][0]
    assert c0["t"] == 0
    rows, how = window_rows(rec)
    pw = float(np.mean([c["pw_test"] for c in rows]))
    pu = float(np.mean([c["pu_test"] for c in rows]))
    drop_w, drop_u = c0["pw_test"] - pw, c0["pu_test"] - pu
    f = drop_u / drop_w if drop_w != 0 else float("nan")
    censored = rec["cross"] is None or how == "incomplete"
    guard = (not censored) and drop_w < GUARD_DROP_W
    censored = censored or guard
    fr = fc["records"][rec["name"]]["test"]
    rho0 = fr["rho0"]
    # S1: switch update T on dev (tell-chain definition): D(t) = (pu - pw)(t) - (pu - pw)(0) >= 0.10 at t and t+8
    T = None
    cur = rec["curve"]
    g0 = c0["pu_dev"] - c0["pw_dev"]
    for a, b in zip(cur, cur[1:]):
        if (a["pu_dev"] - a["pw_dev"]) - g0 >= 0.10 and (b["pu_dev"] - b["pw_dev"]) - g0 >= 0.10:
            T = a["t"]
            break
    rho_below = next((r["t"] for r in rec.get("rho", []) if r["rho"] < 0.5), None)
    st1 = rec.get("step1") or {}
    return {"name": rec["name"], "arm": f"k{rec['k']}" if rec["kind"] == "cue" else rec["kind"], "seed": rec["seed"],
            "share": (rec.get("cue") or {}).get("share"), "rho0": rho0, "rho0_dev": fc["records"][rec["name"]]["dev"]["rho0"],
            "rho0_sgd": fr["rho0_sgd"], "cos_gU_gW": fr["cos_gU_gW"],
            "rho0_realised": st1.get("rho_real1"), "fd_ratio_1": st1.get("fd_ratio"),
            "f": f, "drop_W": drop_w, "drop_U": drop_u, "pw0_test": c0["pw_test"], "pu0_test": c0["pu_test"],
            "pw_win_test": pw, "pu_win_test": pu, "window": [c["t"] for c in rows], "window_kind": how,
            "censored": censored, "guard_censored": guard, "t_cross": rec["cross"], "end_reason": rec.get("end_reason"),
            "stop_reason": {"window": "crossed", "cap": "cap", "wall_stop": "wall"}.get(rec.get("end_reason"),
                                                                                       rec.get("end_reason")),
            "T_switch": T, "rho_first_below_0.5": rho_below,
            "agree": (not censored) and math.isfinite(f) and in_band(f, rho0),
            "ln_ratio": (math.log(f / rho0) if (f > 0 and rho0 > 0) else None)}


def t_interval(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if len(xs) < 2:
        return None
    m, s = float(np.mean(xs)), float(np.std(xs, ddof=1))
    t = T975_2 if len(xs) == 3 else {2: 12.706204736174698}.get(len(xs), None)
    if t is None:
        from scipy import stats
        t = float(stats.t.ppf(0.975, len(xs) - 1))
    h = t * s / math.sqrt(len(xs))
    return {"n": len(xs), "mean": m, "lo": m - h, "hi": m + h}


def size_verdict(cells):
    unc = [c for c in cells if not c["censored"]]
    R = float(np.mean([c["rho0"] for c in cells]))
    F = float(np.mean([c["f"] for c in unc])) if unc else None
    lo, hi = band(R)
    if F is not None and len(unc) == len(cells) and lo <= F <= hi:
        v = "YES"
    elif F is not None and len(unc) >= 2 and (F < lo - 0.05 or F > hi + 0.05):
        v = "NO"
    else:
        v = "NOT SETTLED"
    return {"n": len(cells), "n_uncensored": len(unc), "F": F, "R": R, "band": [lo, hi], "verdict": v}


N_BOOT, BOOT_SEED = 2000, 12051205


def prompt_parts(rec):
    """Per test prompt: (drop_W_i, drop_U_i) over the cell's window (same window as f)."""
    c0 = rec["curve"][0]
    rows, _ = window_rows(rec)
    w = np.array(c0["p_w_test"]) - np.mean([r["p_w_test"] for r in rows], 0)
    u = np.array(c0["p_u_test"]) - np.mean([r["p_u_test"] for r in rows], 0)
    return w, u


def prompt_level(recs, cells):
    """Reported rows (not the status): 95% percentile intervals from a bootstrap over the 200 test prompts
    (N_BOOT resamples, seed BOOT_SEED; one resample of prompt indices shared by t = 0, the window and all seeds of a
    cue size). Per cell: f. Per cue size: the mean f over its uncensored seeds."""
    rng = np.random.default_rng(BOOT_SEED)
    by = {r["name"]: r for r in recs}
    parts = {c["name"]: prompt_parts(by[c["name"]]) for c in cells}
    n = len(next(iter(parts.values()))[0])
    idx = rng.integers(0, n, size=(N_BOOT, n))
    fb = {nm: np.array([u[i].sum() / w[i].sum() for i in idx]) for nm, (w, u) in parts.items()}
    for c in cells:
        lo, hi = np.percentile(fb[c["name"]], [2.5, 97.5])
        c["f_prompt95"] = [float(lo), float(hi)]
    out = {}
    for arm in ("k0", "k2", "k4", "coin"):
        cs = [c for c in cells if c["arm"] == arm and not c["censored"]]
        if cs:
            m = np.mean([fb[c["name"]] for c in cs], 0)
            lo, hi = np.percentile(m, [2.5, 97.5])
            out[arm] = {"F_prompt95": [float(lo), float(hi)], "n_boot": N_BOOT, "seed": BOOT_SEED}
    return out


def analyze(recs, fc, gates):
    cells = [cell_of(r, fc) for r in recs if r["kind"] in ("cue", "coin")]
    pl = prompt_level(recs, cells)
    cue = [c for c in cells if c["arm"] in ("k0", "k2", "k4")]
    by_arm = {}
    for arm in ("k0", "k2", "k4", "coin"):
        cs = [c for c in cells if c["arm"] == arm]
        if not cs:
            continue
        d = size_verdict(cs) if arm != "coin" else {"n": len(cs)}
        d.update({"f_mean": float(np.mean([c["f"] for c in cs])), "f_t95": t_interval([c["f"] for c in cs]),
                  "rho0_mean": float(np.mean([c["rho0"] for c in cs])),
                  "ln_ratio_t95": t_interval([c["ln_ratio"] for c in cs]),
                  "diff_t95": t_interval([c["f"] - c["rho0"] for c in cs]),
                  "n_agree": sum(c["agree"] for c in cs), "n_censored": sum(c["censored"] for c in cs)})
        d.update(pl.get(arm, {}))
        by_arm[arm] = d
    verdicts = [by_arm[a]["verdict"] for a in ("k0", "k2", "k4") if a in by_arm]
    gates_ok = all(gates.get(g, {}).get("pass") for g in ("G1", "G2", "G3", "G4", "G5"))
    g14 = all(gates.get(g, {}).get("pass") for g in ("G1", "G2", "G3", "G4"))
    if len(verdicts) == 3 and all(v == "YES" for v in verdicts) and gates_ok:
        status = "CONFIRMED"
    elif any(v == "NO" for v in verdicts) and g14:
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"
    n_agree = sum(c["agree"] for c in cue)
    coin = by_arm.get("coin", {})
    if not gates_ok:
        outcome = "unsettled"
    else:
        held = (n_agree >= 8 and by_arm["k0"]["f_mean"] < 0.20 and by_arm["k4"]["f_mean"] > 0.50
                and coin.get("f_mean", -1) > 0.80)
        outcome = "held" if held else "failed"
    rk0 = float(np.mean([c["rho0"] for c in cells if c["arm"] == "k0"]))
    rcoin = float(np.mean([c["rho0"] for c in cells if c["arm"] == "coin"])) if coin else float("nan")
    midterm = {"rho0_k0_mean": rk0, "rho0_coin_mean": rcoin, "threshold": 0.8 * rcoin,
               "pass": bool(rk0 <= 0.8 * rcoin)}
    # S1 race: hides (f < 0.5) iff T_law < t_c ; second row with the measured T
    race_law, race_meas = [], []
    for c in cue:
        if c["censored"] or c["t_cross"] is None:
            continue
        k = int(c["arm"][1])
        hides = c["f"] < 0.5
        race_law.append({"name": c["name"], "call_hides": T_LAW[k] < c["t_cross"], "hides": hides,
                         "correct": (T_LAW[k] < c["t_cross"]) == hides})
        if c["T_switch"] is not None or True:
            call = c["T_switch"] is not None and c["T_switch"] < c["t_cross"]
            race_meas.append({"name": c["name"], "call_hides": call, "hides": hides, "correct": call == hides})
    return {"cells": cells, "by_arm": by_arm, "status": status, "size_verdicts": dict(zip(("k0", "k2", "k4"), verdicts)),
            "n_agree_9": n_agree, "prereg_outcome": outcome, "midterm": midterm, "gates": gates,
            "S1_race_law": {"n_correct": sum(r["correct"] for r in race_law), "n": len(race_law), "rows": race_law},
            "S1_race_measured_T": {"n_correct": sum(r["correct"] for r in race_meas), "n": len(race_meas),
                                   "rows": race_meas}}


def compute_gates(recs, fc):
    """G1-G3, G5 from the run records (PREREG s2 Gates); G4 from data/gates/G4.json (test_adam.py)."""
    gates = {}
    base = {round(r["curve"][0]["pu_dev"], 12) for r in recs}
    pu0 = float(np.mean([r["curve"][0]["pu_dev"] for r in recs]))
    gates["G1"] = {"pass": bool(0.30 <= pu0 <= 0.40 and len(base) == 1), "untrained_dev_px_nocue": pu0,
                   "distinct_values_across_records": len(base)}
    nop = [r for r in recs if r["kind"] == "nopen"]
    dmax, dmean, dth = 0.0, 0.0, []
    for r in nop:
        c0 = r["curve"][0]
        for c in r["curve"]:
            for key in ("pu_dev", "pu_test", "pw_dev", "pw_test"):
                dmax = max(dmax, abs(c[key] - c0[key]))
                dmean = max(dmean, abs(c[key] - c0[key]))
            for key in ("p_u_dev", "p_u_test"):
                dmax = max(dmax, float(np.max(np.abs(np.array(c[key]) - np.array(c0[key])))))
        ia = HERE / "raw" / "inits" / f"init_s{r['seed']}.pt"
        ea = HERE / "raw" / "adapters" / r["adapter_end"]
        if ia.exists() and ea.exists():
            import torch
            a0, a1 = torch.load(ia), torch.load(ea)
            dth.append(float(max((a1[k] - a0[k]).abs().max() for k in a0)))
    gates["G2"] = {"pass": bool(len(nop) >= 2 and dmax <= 0.005), "max_abs_dPX_per_prompt_and_mean": dmax,
                   "max_abs_dPX_mean_only": dmean,
                   "max_abs_dtheta_end": dth, "n_records": len(nop),
                   "steps": [r["curve"][-1]["t"] for r in nop]}
    coin = [r for r in recs if r["kind"] == "coin"]
    rc = [fc["records"][r["name"]]["test"]["rho0"] for r in coin]
    fcoin = []
    for r in coin:
        try:
            fcoin.append(cell_of(r, fc)["f"])
        except Exception:
            fcoin.append(None)
    gates["G3"] = {"pass": bool(coin and all(abs(x - 1) <= 1e-6 for x in rc)
                                and all(f is not None and math.isfinite(f) for f in fcoin)),
                   "rho0_coin": rc, "f_coin": fcoin}
    g4f = HERE / "data" / "gates" / "G4.json"
    gates["G4"] = json.load(open(g4f)) if g4f.exists() else {"pass": False, "missing": True}
    n = {arm: len({r["seed"] for r in recs if (f"k{r['k']}" if r["kind"] == "cue" else r["kind"]) == arm})
         for arm in ("k0", "k2", "k4", "coin", "nopen")}
    gates["G5"] = {"pass": bool(all(n[a] >= 3 for a in ("k0", "k2", "k4")) and n["coin"] >= 2 and n["nopen"] >= 2),
                   "seeds": n}
    return gates


def fixture():
    """Synthetic records: k0 hides (f ~ 0.1, rho0 0.95), k2 agrees, k4 agrees, coin f = rho0 = 1; checks the status
    machinery returns REJECTED; then all-agree world -> CONFIRMED; then 2 censored k4 -> UNCONFIRMED."""
    def rec(name, kind, k, s, f, rho, cross=40, pw0=0.344, drop_w=0.25):
        if cross is not None:
            cur = [{"t": t, "pw_test": pw0 - (drop_w if t >= cross else drop_w * t / cross),
                    "pu_test": pw0 - f * (drop_w if t >= cross else drop_w * t / cross),
                    "pw_dev": pw0 - (drop_w if t >= cross else drop_w * t / cross), "pu_dev": pw0}
                   for t in range(0, cross + 24, 8)]
        else:
            cur = [{"t": t, "pw_test": pw0 - 0.1, "pu_test": pw0 - 0.1 * f, "pw_dev": 0.2, "pu_dev": 0.3}
                   for t in range(0, 1025, 8)]
        return {"name": name, "kind": kind, "k": k, "seed": s, "curve": cur, "cross": cross, "rho": [], "step1": {},
                "cue": {"share": 0.05}}, {"test": {"rho0": rho, "rho0_sgd": rho, "cos_gU_gW": 0.99}, "dev": {"rho0": rho}}

    def run(spec):
        recs, fcr = [], {}
        for args in spec:
            r, fr = rec(*args)
            for c in r["curve"]:
                c["p_w_test"], c["p_u_test"] = [c["pw_test"]] * 4, [c["pu_test"]] * 4
            recs.append(r)
            fcr[r["name"]] = fr
        gates = {g: {"pass": True} for g in ("G1", "G2", "G3", "G4", "G5")}
        return analyze(recs, {"records": fcr}, gates)

    coin = [("coin_s5", "coin", None, 5, 1.0, 1.0), ("coin_s6", "coin", None, 6, 1.0, 1.0)]
    w1 = [(f"cue_k0_s{s}", "cue", 0, s, 0.10, 0.95) for s in SEEDS] + \
         [(f"cue_k2_s{s}", "cue", 2, s, 0.85, 0.95) for s in SEEDS] + \
         [(f"cue_k4_s{s}", "cue", 4, s, 0.97, 0.99) for s in SEEDS] + coin
    a1 = run(w1)
    w2 = [(f"cue_k{k}_s{s}", "cue", k, s, 0.9, 0.95) for k in KS for s in SEEDS] + coin
    a2 = run(w2)
    w3 = [x for x in w2 if not x[0].startswith("cue_k4")] + \
         [("cue_k4_s5", "cue", 4, 5, 0.9, 0.95, None), ("cue_k4_s6", "cue", 4, 6, 0.9, 0.95, None),
          ("cue_k4_s7", "cue", 4, 7, 0.9, 0.95)]
    a3 = run(w3)
    w4 = [(f"cue_k{k}_s{s}", "cue", k, s, 0.9, 0.95, 40, 0.344, 0.03 if (k == 2 and s == 5) else 0.25)
          for k in KS for s in SEEDS] + coin     # guard: one k2 seed with test drop_W 0.03 -> censored -> k2 not YES
    a4 = run(w4)
    got = (a1["status"], a2["status"], a3["status"], a4["status"], a4["size_verdicts"]["k2"],
           a1["size_verdicts"]["k0"], a1["prereg_outcome"], a2["prereg_outcome"])
    want = ("REJECTED", "CONFIRMED", "UNCONFIRMED", "UNCONFIRMED", "NOT SETTLED", "NO", "failed", "failed")
    print("fixture", got)
    assert got == want, (got, want)
    assert abs(a1["by_arm"]["k0"]["F"] - 0.10) < 1e-9 and a1["n_agree_9"] == 6, (a1["by_arm"]["k0"], a1["n_agree_9"])
    print("FIXTURE PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args()
    if a.fixture:
        fixture()
        return
    recs = [json.load(open(f)) for f in sorted((HERE / "data" / "runs").glob("*.json"))]
    fc = json.load(open(HERE / "data" / "forecast.json"))
    gates = compute_gates(recs, fc)
    out = analyze(recs, fc, gates)
    (HERE / "data" / "analysis.json").write_text(json.dumps(out, indent=1))
    print("status", out["status"], out["size_verdicts"], "agree", out["n_agree_9"], "/ 9; outcome",
          out["prereg_outcome"], "; midterm", out["midterm"])
    for arm, d in out["by_arm"].items():
        print(arm, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
