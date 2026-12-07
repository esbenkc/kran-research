"""analysis.json from the saved attack files (PREREG 2(3), 2(6), 2(7), 2(9)). Reads only files under data/.
Usage: python analyze_key.py --project PROJECT_DIR
"""
import argparse, glob, json, math, os
import numpy as np
from scipy import stats

from select_key import nstar

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
a = ap.parse_args()
P = a.project
D = f"{P}/data"
fc = json.load(open(f"{D}/forecasts.json"))["cells"]
sel = json.load(open(f"{D}/calib/selection.json"))
TRAIN_TOKENS = 13_107_200


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def load_grid(d):
    """merge a grid's part files (attack_main.json or attack_main_<part>.json) into one record."""
    fs = sorted(glob.glob(f"{d}/attack_main*.json"))
    if not fs:
        return None, []
    parts = [json.load(open(f)) for f in fs]
    res = dict(parts[0])
    res["cells"] = [c for r in parts for c in r["cells"]]
    res["restarts"] = [x for r in parts for x in r["restarts"]]
    res["samples"] = [x for r in parts for x in r.get("samples", [])]
    return res, [os.path.relpath(f, P) for f in fs]


def curve(res):
    return sorted((c["N"], c["gap_closed"]) for c in res["cells"] if c.get("mult", 1) == 1)


def token_passes(res, N):
    """sum over all steps and restarts of the attack at budget N (seqs x ctx per step per restart)."""
    ar = res["args"]
    return sum(r["S"] for r in res["restarts"] if r["N"] == N and r.get("mult", 1) == 1) * ar["seqs"] * ar["ctx"]


out = {"runs": [], "positive_control": [], "convergence": None, "nulls": [], "midterm": {}, "selection": sel}
for arm in ["coupling", "table", "rot"]:
    for s in [1, 2, 3]:
        name = f"{arm}_s{s}"
        f = fc.get(name)
        for fam in ["table", "coupling", "rot", "linear"]:
            res, files = load_grid(f"{D}/attacks/{name}/{fam}")
            if res is None:
                continue
            cv = curve(res)
            ns = nstar(cv)
            rec = {"arm": arm, "seed": s, "family": fam, "Delta": res["L_ref"] - res["L_true"],
                   "L_ref": res["L_ref"], "L_true": res["L_true"], "family_params": res["family_params"],
                   "cells": [{"N": c["N"], "g": c["gap_closed"], "own_loss": c["own_loss"], "L_att": c["L_att"],
                              "table_rel_err": c.get("table_rel_err"), "token_passes": token_passes(res, c["N"]),
                              "compute_frac": 4 * token_passes(res, c["N"]) / (6 * TRAIN_TOKENS)}
                             for c in sorted(res["cells"], key=lambda c: c["N"]) if c.get("mult", 1) == 1],
                   "Nstar": ns, "censored": ns is None, "top": max(n for n, _ in cv), "file": files[0], "files": files}
            if ns is not None:   # PREREG 2(7) accounting at N* itself: steps(N*) x B x 128 x restarts, 4P vs 6P x 13.1M
                ar = res["args"]
                tp = max(ar["smin"], math.ceil(ar["passes"] * ns / (ar["seqs"] * ar["ctx"]))) * ar["seqs"] * ar["ctx"] * ar["restarts"]
                rec.update({"token_passes_at_Nstar": tp, "compute_frac_at_Nstar": 4 * tp / (6 * TRAIN_TOKENS),
                            "text_frac_at_Nstar": ns / TRAIN_TOKENS})
            if f and fam == "table":   # the frozen forecast prices the table attack only
                rec.update({"F": f["F"], "band": f["band"], "Nstar_over_F": None if ns is None else ns / f["F"],
                            "in_band": None if ns is None else (f["band"][0] <= ns <= f["band"][1]),
                            "side": None if ns is None else ("below" if ns < f["band"][0] else "above" if ns > f["band"][1] else "in"),
                            "g_F_at": f.get("g_F_at"), "F_eff": f.get("F_eff"), "g_eff_at": f.get("g_eff_at")})
                if ns is None:
                    rec["side"] = "above" if 2 * f["F"] <= rec["top"] else "unscorable"
            out["runs"].append(rec)
        for sub in ["table_pc_P10", "table_pc"]:   # s1's first control ran at P = 5 (before the passes check); P = 10 re-run preferred
            pc = load(f"{D}/attacks/{name}/{sub}/attack_pc.json")
            if pc:
                c = pc["cells"][0]
                out["positive_control"].append({"arm": arm, "seed": s, "N": c["N"], "g_end": c["gap_closed"], "passes": pc["args"]["passes"],
                                                "pass": c["gap_closed"] >= 0.9, "file": f"data/attacks/{name}/{sub}/attack_pc.json"})
                break

# status (PREREG 2(6)) on the coupling arm, attack (A) = family 'table'
st = [r for r in out["runs"] if r["arm"] == "coupling" and r["family"] == "table"]
pcs = [p for p in out["positive_control"] if p["arm"] == "coupling"]
conv = load(f"{D}/attacks/coupling_s1/table_conv/convergence.json")
out["convergence"] = conv
mid = {k: load(f"{D}/midterm/{k}.json") for k in ["midterm_ab_coupling_s1"]}
out["midterm"] = mid
sides = [r["side"] for r in st]
ok_pc = len(pcs) == 3 and all(p["pass"] for p in pcs)
ok_conv = bool(conv and conv.get("converged"))
ok_mid = bool(mid["midterm_ab_coupling_s1"] and mid["midterm_ab_coupling_s1"]["midterm_a_pass"]
              and mid["midterm_ab_coupling_s1"]["midterm_b_pass"]) and any(p["seed"] == 1 and p["pass"] for p in pcs)
if len(st) == 3 and all(x == "in" for x in sides) and ok_pc and ok_conv and ok_mid:
    status = "CONFIRMED"
elif len(st) == 3 and (all(x == "below" for x in sides) or all(x == "above" for x in sides)) and ok_pc and ok_conv and ok_mid:
    status = "REJECTED"
else:
    status = "UNCONFIRMED"
lr = [math.log2(r["Nstar"] / r["F"]) for r in st if r["Nstar"]]
ci = None
if len(lr) >= 2:
    m, se = float(np.mean(lr)), float(np.std(lr, ddof=1) / math.sqrt(len(lr)))
    t = stats.t.ppf(0.975, len(lr) - 1)
    ci = {"mean_log2_ratio": m, "ci_log2": [m - t * se, m + t * se], "ratio": 2 ** m, "ci_ratio": [2 ** (m - t * se), 2 ** (m + t * se)],
          "n": len(lr), "method": f"t-interval over {len(lr)} seeds (df {len(lr) - 1}) on log2(N*/F)"}
out["status"] = {"status": status, "sides": sides, "positive_control_ok": ok_pc, "convergence_ok": ok_conv,
                 "midterm_ok": ok_mid, "seed_level": ci}

# scout prediction (PREREG 2(7)): per coupling seed, attacker = lowest own loss among A/B/C at each N
P_BODY = None
scout = []
for s in [1, 2, 3]:
    runs = {r["family"]: r for r in out["runs"] if r["arm"] == "coupling" and r["seed"] == s}
    win = None
    for N in sorted({c["N"] for r in runs.values() for c in r["cells"]}):
        cand = [(c["own_loss"], fam, c) for fam, r in runs.items() for c in r["cells"] if c["N"] == N and c["own_loss"] == c["own_loss"]]
        if not cand:
            continue
        ol, fam, c = min(cand, key=lambda x: x[0])
        if c["g"] >= 0.9 and win is None:
            win = {"N": N, "family": fam, "g": c["g"], "token_passes": c["token_passes"]}
    scout.append({"seed": s, "first_N_g90": win})
out["scout"] = scout
json.dump(out, open(f"{D}/analysis.json", "w"), indent=1)
print(json.dumps(out["status"], indent=1))
for r in out["runs"]:
    print(r["arm"], r["seed"], r["family"], "N*", None if r["Nstar"] is None else round(r["Nstar"]), "F", r.get("F"), r.get("side"))
