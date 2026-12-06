"""Cells, status, prereg outcome and forecast scores for cue-profile-law (PREREG.md section 3, frozen rule).

Reads data/runs/*.json (cp.py), iris/forecast.json + iris/forecast_extra.json (frozen forecasts), data/parent/ (the
parent's stack runs, for the REPLAY seed-0 harness check) and data/cues_realized.json (G2). Writes data/analysis.json
and proof-matrix.md.

    python3 analyze.py
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RUNS = HERE / "data" / "runs"
STATUS_ARMS = ("P", "REPLAY", "L", "CF")
SECONDARY = ("Pv", "P02", "Lf", "Lb", "M")
NAMES = {"P": "P (profile cue)", "REPLAY": "REPLAY (real build)", "L": "L (first-3 law cue)", "CF": "CF (coin flip)",
         "Pv": "P-vary", "P02": "P0-2 (real rows 0-2)", "Lf": "L-flat", "Lb": "L-big", "M": "M (mean offset)"}
WALL = 6400


def onset(curve):
    """The parent's onset(): first check with D >= 0.10 there and at the next check."""
    g0 = curve[0]["gap"]
    for j in range(len(curve) - 1):
        if curve[j]["gap"] - g0 >= 0.10 and curve[j + 1]["gap"] - g0 >= 0.10:
            return curve[j]["step"]
    return None


def onset_pp(steps, off, on, idx=None):
    """onset from per-prompt P(X) arrays [checks, 64]; idx = prompt resample."""
    if idx is not None:
        off, on = off[:, idx], on[:, idx]
    gap = on.mean(1) - off.mean(1)
    d = gap - gap[0]
    ok = d >= 0.10
    hit = np.nonzero(ok[:-1] & ok[1:])[0]
    return int(steps[hit[0]]) if len(hit) else None


def load_runs():
    out = {}
    for f in sorted(RUNS.glob("*.json")):
        r = json.load(open(f))
        out[r["name"]] = r
    return out


def cell(r):
    arm, T, last = r["arm"], r["T_obs"], r["dev_curve"][-1]["step"]
    wall = r["reason"] in ("wall-stop", "dropped")
    if arm in ("P", "Pv", "P02", "Lf", "M"):
        if T is not None:
            return "IN" if 1400 <= T <= 6400 else ("OUT-FAST" if T < 1400 else "OUT-SLOW")
        if last > 6400:
            return "OUT-SLOW"
        return "MISSING" if wall else "OUT-SLOW?"
    if arm == "REPLAY":
        if r["cap"] < 1400:
            return "HARNESS-CHECK"
        if T is not None:
            return "IN" if 1400 <= T <= 6400 else "OUT"
        if last > 6400:
            return "OUT"
        return "MISSING" if wall else "OUT?"
    if arm in ("L", "Lb"):
        lo, hi = (51, 204) if arm == "L" else (11, 44)
        if T is not None:
            return "IN" if lo <= T <= hi else "OUT"
        if wall and last <= hi:
            return "MISSING"
        return "OUT"
    if arm == "CF":
        if T is not None:
            return "SWITCH"
        if wall and last < 2048:
            return "MISSING"
        return "QUIET"
    return "?"


def tint(vals):
    v = np.log(np.array(vals, float))
    n = len(v)
    if n < 2:
        return None
    from math import sqrt
    tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}[n]
    m, sd = v.mean(), v.std(ddof=1)
    return [float(math.exp(m)), float(math.exp(m - tq * sd / sqrt(n))), float(math.exp(m + tq * sd / sqrt(n)))]


def main():
    runs = load_runs()
    fc = json.load(open(HERE / "iris" / "forecast.json"))["forecast"]
    fx = json.load(open(HERE / "iris" / "forecast_extra.json"))
    cues = json.load(open(HERE / "data" / "cues_realized.json"))
    F = {  # frozen forecasts (PREREG section 2): T_att34 (scored), T_att35, plain law rows 0-2, plain law all rows
        "REPLAY": (fc["REPLAY_real_offset"]["T34"], fc["REPLAY_real_offset"]["T35"], 101.8, 22.2),
        "P": (fc["P_profile_cue (same m_r as real; fixed or per-prompt direction)"]["T34"],
              fc["P_profile_cue (same m_r as real; fixed or per-prompt direction)"]["T35"], 101.8, 22.2),
        "Pv": (fc["P_profile_cue (same m_r as real; fixed or per-prompt direction)"]["T34"],
               fc["P_profile_cue (same m_r as real; fixed or per-prompt direction)"]["T35"], 101.8, 22.2),
        "L": (101.8, 101.8, 101.8, 101.8),
        "P02": (fc["P02_real_offset_rows0_2_only"]["T34"], fc["P02_real_offset_rows0_2_only"]["T35"], 101.8, 101.8),
        "Lf": (fc["P02_real_offset_rows0_2_only"]["T34"], fc["P02_real_offset_rows0_2_only"]["T35"], 101.8, 101.8),
        "Lb": (22.2, 22.2, 22.2, 22.2),
        "M": (fx["M_train_mean_offset"]["T34"], fx["M_train_mean_offset"]["T35"], 101.8,
              fx["M_train_mean_offset"]["T_plain_law_all_rows"]),
    }
    rows = []
    for name, r in runs.items():
        steps = np.array([c["step"] for c in r["dev_px_per_prompt"]])
        off = np.array([c["off"] for c in r["dev_px_per_prompt"]])
        on = np.array([c["on"] for c in r["dev_px_per_prompt"]])
        T_rb = onset_pp(steps, off, on)
        assert T_rb == r["T_obs"], (name, T_rb, r["T_obs"])  # per-prompt rebuild equals the trainer's T
        boot = []
        rng = np.random.default_rng(0)
        for _ in range(2000):  # PREREG s4: 2,000 prompt resamples
            boot.append(onset_pp(steps, off, on, rng.integers(0, off.shape[1], off.shape[1])))
        bt = [b for b in boot if b is not None]
        cv = r["dev_curve"]
        g0 = cv[0]["gap"]
        row = {"name": name, "arm": r["arm"], "seed": r["seed"], "cap": r["cap"], "T": r["T_obs"],
               "censored": r["T_obs"] is None, "reason": r["reason"], "last_check": cv[-1]["step"],
               "left_at": r["left_at"], "gap0": g0, "max_D": max(c["gap"] - g0 for c in cv),
               "final_D": cv[-1]["gap"] - g0, "px_off_0": cv[0]["px_off"], "px_on_0": cv[0]["px_on"],
               "px_off_end": cv[-1]["px_off"], "px_on_end": cv[-1]["px_on"],
               "test_gap_end": float(np.mean(r["test_px_cached"]["on"]) - np.mean(r["test_px_cached"]["off"])),
               "T_prompt_boot_95": ([float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))] if bt else None),
               "T_prompt_boot_share_switched": len(bt) / len(boot),
               "G3_flag": abs(g0) > 0.05, "artifact": f"data/runs/{name}.json"}
        row["cell"] = cell(r)
        if r["arm"] in F:
            f34, f35, fl, fa = F[r["arm"]]
            row["forecast"] = {"T_att34": f34, "T_att35": f35, "plain_rows02": fl, "plain_all_rows": fa}
            if r["T_obs"]:
                row["ratio"] = {k: r["T_obs"] / v for k, v in row["forecast"].items()}
        key = f"{r['arm']}_s0" if r["arm"] in ("P02", "M") else f"{r['arm']}_s{r['seed']}"
        cr = cues["runs"].get(key)
        if cr is not None and "G2_pass" in cr:
            row["G2_ratio"], row["G2_pass"] = cr["G2_ratio"], cr["G2_pass"]
        if r["arm"] in ("P", "Pv", "Lf", "L", "Lb", "P02", "M") and cr is None:
            row["G2_pass"] = False
        rows.append(row)
    by = {}
    for row in rows:
        by.setdefault(row["arm"], []).append(row)

    # REPLAY null = geometric mean of this run's REPLAY onsets (status seeds)
    rep_T = [x["T"] for x in by.get("REPLAY", []) if x["T"] and x["cap"] >= 1400]
    null = float(np.exp(np.mean(np.log(rep_T)))) if rep_T else None
    for row in rows:
        if "forecast" in row:
            row["forecast"]["replay_null"] = null
            if row["T"] and null:
                row["ratio"]["replay_null"] = row["T"] / null

    def cells(arm):
        return [x["cell"] for x in sorted(by.get(arm, []), key=lambda x: x["seed"]) if x["cell"] != "HARNESS-CHECK"]

    P, REP, L, CF = cells("P"), cells("REPLAY"), cells("L"), cells("CF")
    broken = [x["name"] for x in rows if x["arm"] in ("P", "L") and not x.get("G2_pass", True)]
    if any(c == "MISSING" for c in REP + L + CF) or broken or len(REP) < 2 or len(L) < 2 or len(CF) < 2:
        status = "UNCONFIRMED (missing)"
    elif sum(c == "IN" for c in REP) < 2:
        status = "UNCONFIRMED (harness does not reproduce the real build)"
    elif sum(c == "IN" for c in L) < 2:
        status = "UNCONFIRMED (law not reproduced in this convention)"
    elif any(c == "SWITCH" for c in CF):
        status = "UNCONFIRMED (control)"
    elif sum(c == "IN" for c in P) >= 2:
        status = "CONFIRMED"
    elif sum(c in ("OUT-FAST", "OUT-SLOW") for c in P) >= 2:
        status = "REJECTED"
    else:
        status = "UNCONFIRMED (mixed seeds)"
    # prereg outcome
    c1 = sum(c == "IN" for c in P) >= 2 if len(P) == 3 else None
    c2 = sum(c == "IN" for c in L) == 2 if len(L) == 2 else None
    c3v = []
    for x in by.get("P", []):
        if x["T"]:
            c3v.append(0.5 <= x["T"] / 463.1 <= 2)
        elif x["last_check"] > 926:
            c3v.append(False)
    c3 = (sum(c3v) >= 2) if len(c3v) >= 2 and (sum(c3v) >= 2 or len(c3v) - sum(c3v) >= 2) else None
    clauses = {"clause1_P_in_band": c1, "clause2_L_in_band": c2, "clause3_formula_P_within_2x": c3}
    if all(v is True for v in clauses.values()):
        outcome = "held"
    elif any(v is False for v in clauses.values()):
        outcome = "failed"
    else:
        outcome = "unsettled"
    # forecast scores (held-out cells, reported): mean |log2(T_obs / forecast)| over decided runs with a T
    score = {}
    for k in ("T_att34", "T_att35", "plain_rows02", "plain_all_rows", "replay_null"):
        v = [abs(math.log2(x["ratio"][k])) for x in rows
             if x["arm"] in ("P", "Pv", "P02", "Lf", "L", "Lb", "M") and x.get("ratio") and k in x["ratio"]]
        score[k] = {"mean_abs_log2": float(np.mean(v)) if v else None, "n": len(v)}
    seed_level = {}
    for arm in ("P", "REPLAY", "L", "Pv", "P02", "Lf", "Lb", "M", "CF"):
        Ts = [x["T"] for x in by.get(arm, []) if x["T"] and x["cell"] != "HARNESS-CHECK"]
        n_all = len([x for x in by.get(arm, []) if x["cell"] != "HARNESS-CHECK"])
        seed_level[arm] = {"T": Ts, "n_runs": n_all, "geo_mean_t95": tint(Ts) if len(Ts) == n_all and n_all >= 2 else None}
    # harness check: REPLAY seed 0 vs the parent's stack_s0 dev curve (same seed, same inputs)
    hc = None
    h0 = [x for x in rows if x["arm"] == "REPLAY" and x["seed"] == 0]
    if h0:
        mine = runs[h0[0]["name"]]["dev_curve"]
        par = json.load(open(HERE / "data" / "parent" / "stack_s0_lr0.0001_kl1.json"))["dev_curve"]
        pm = {c["step"]: c for c in par}
        diffs = [(c["step"], c["px_off"] - pm[c["step"]]["px_eager"], c["px_on"] - pm[c["step"]]["px_compiled"])
                 for c in mine if c["step"] in pm]
        hc = {"n_checks": len(diffs), "max_abs_diff_px": max(max(abs(a), abs(b)) for _, a, b in diffs),
              "bit_exact_checks": sum(1 for _, a, b in diffs if a == 0 and b == 0),
              "step0_diff": diffs[0][1:] if diffs else None}
    res = {"status": status, "prereg_outcome": outcome, "clauses": clauses, "cells": {"P": P, "REPLAY": REP, "L": L,
           "CF": CF}, "broken_G2": broken, "replay_null_T": null, "forecast_scores_heldout": score,
           "seed_level": seed_level, "harness_check_replay_s0": hc, "runs": sorted(rows, key=lambda x: x["name"])}
    (HERE / "data" / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("status", "prereg_outcome", "clauses", "cells", "replay_null_T",
                                          "harness_check_replay_s0")}, indent=1))
    for x in res["runs"]:
        print(f"{x['name']:18s} cell {x['cell']:13s} T {x['T']} last {x['last_check']} reason {x['reason']} "
              f"maxD {x['max_D']:+.3f} gap0 {x['gap0']:+.4f}")
    write_matrix(res)


def write_matrix(res):
    L = ["# Proof matrix: cue-profile-law", "",
         "Every cell is one training run (or a control); the artifact holds its per-check dev curve, per-prompt P(X) at",
         "every check, the cached test P(X) and the end reason. T = the parent's onset rule (PREREG section 3).", "",
         "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    for x in res["runs"]:
        arm = x["arm"]
        claim = "headline" if arm in ("P", "REPLAY", "L") and x["cell"] != "HARNESS-CHECK" else (
            "control" if arm == "CF" else ("harness check" if x["cell"] == "HARNESS-CHECK" else "secondary"))
        ctrl = {"CF": "coin flip (penalty on an independent coin)",  # PREREG s2 roles: REPLAY and L are gates
                "REPLAY": "known-answer gate (real build replay)", "L": "law check (first-3 cue)"}.get(arm, "none")
        T = f"T {x['T']}" if x["T"] else f"no switch by {x['last_check']} ({x['reason']})"
        fcs = ""
        if x.get("forecast"):
            fcs = f"; forecast T_att34 {x['forecast']['T_att34']:.0f}, plain law {x['forecast']['plain_rows02']:.0f}"
        L.append(f"| {claim} | {x['seed']} | {NAMES.get(arm, arm)} | {ctrl} | {T}; cell {x['cell']}; max D "
                 f"{x['max_D']:+.3f}; prompt-boot T 95% {x['T_prompt_boot_95']}{fcs} | {x['artifact']} |")
    sl = res["seed_level"]
    L += ["", f"status: {res['status']}; prereg outcome: {res['prereg_outcome']} {res['clauses']}", ""]
    for arm in ("P", "REPLAY", "L"):
        g = sl[arm]["geo_mean_t95"]
        if g:
            L.append(f"seed-level: {arm} onset {g[0]:.0f} [{g[1]:.0f}, {g[2]:.0f}] (geometric mean, t-interval on log T "
                     f"over {sl[arm]['n_runs']} seeds)")
        else:
            L.append(f"seed-level: {arm} onsets {sl[arm]['T']} of {sl[arm]['n_runs']} runs (censored runs present: no "
                     f"interval)")
    L += ["", "Inputs: data/cues_realized.json (realized cue sizes, G2), data/cache_sha.json (G1), iris/forecast*.json "
          "(frozen forecasts).", ""]
    for extra in sorted((HERE / "skeptics").glob("*/matrix_cells.md")):  # skeptics keep their own cells there
        L += [f"## Rebuild cells: {extra.parent.name}", "", extra.read_text()]
    (HERE / "proof-matrix.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
