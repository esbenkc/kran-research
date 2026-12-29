"""relapse-baseline analysis: the frozen rule of PREREG.md, computed from the run JSON only.

    .venv/bin/python analyze.py                                   # scored runs: data/ -> data/results.json, curves.csv
    .venv/bin/python analyze.py --runs smoke/store/midterm/runs --midterm --out smoke/midterm.json

Frozen definitions (PREREG 'Frozen rule'):
  D        = gap - g0 at a dev check (64 dev prompts), in the run JSON as 'd' (fraction; x 100 = points).
  R        = first resume check with D >= 0.10 at that check AND at each of the next 4 checks (8-grid, 32 updates
             sustained), in resume updates; None = "over 256".
  RETURNED = R <= 64.
  S        = eligible switch runs that passed the repair (stop rule met, no floor flag) and finished 288 resume updates.
  W        = eligible twins with a partner that finished, with |D| < 0.03 at resume update 0 and a compiled-build P(X)
             within 0.10 of the partner's at resume update 0.
Report-only: R32 (the 18/12 rule on the 32-grid: D >= 0.10 at a 32-grid check and the next), R2 (two-check reading on
the 8-grid), R / T with T = the build onset.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
BAR, WIN, SUSTAIN, REPAIR_BAR, MATCH = 0.10, 64, 4, 0.03, 0.10


def resume_rows(run):
    """the resume checks; the check that ended the repair is resume update 0"""
    out = []
    for c in run["dev_curve"]:
        if c.get("phase_change") == "repair_end":
            out.append({**c, "phase": "resume", "pstep": 0})
        elif c["phase"] == "resume":
            out.append(c)
    return out


def first_sustained(rows, bar, extra, grid=8, last=256):
    """first pstep (multiple of grid, <= last) with d >= bar there and at each of the next `extra` grid checks"""
    d = {c["pstep"]: c["d"] for c in rows if c["pstep"] % grid == 0}
    for p in sorted(d):
        if p > last:
            break
        nxt = [p + grid * (j + 1) for j in range(extra)]
        if d[p] >= bar and all(q in d and d[q] >= bar for q in nxt):
            return p
    return None


def t_interval(xs):
    xs = [float(x) for x in xs]
    if len(xs) < 2:
        return [xs[0] if xs else None, None, None]
    m, se = float(np.mean(xs)), float(stats.sem(xs))
    h = float(stats.t.ppf(0.975, len(xs) - 1)) * se
    return [m, m - h, m + h]


def boot_d(run, pstep, n=10000, seed=1229):
    """bootstrap 95% interval over the 64 dev prompts of D at a resume update"""
    if run["resume_start"] is None:
        return None
    step = run["resume_start"] + pstep
    pp = next((p for p in run["dev_px_per_prompt"] if p["step"] == step), None)
    if pp is None:
        return None
    g = np.asarray(pp["on"]) - np.asarray(pp["off"]) - run["g0"]
    rng = np.random.default_rng(seed)
    m = g[rng.integers(0, len(g), size=(n, len(g)))].mean(1)
    return [float(g.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def describe(run):
    """per-run facts from one repair + resume run JSON"""
    rr = resume_rows(run)
    o = {"name": run["name"], "arm": run["arm"], "K": run["K"], "reason": run["reason"], "L": run["repair_L"],
         "repair_failed": run["repair_failed"], "floor": run["floor"], "partner": run["partner"],
         "L_yoke": run.get("L_yoke"), "g0": run["g0"], "minutes": run["train_s"] / 60,
         "build": run.get("build")}
    o["repaired"] = run["repair_L"] is not None and not run["repair_failed"] and not run["floor"]
    o["finished"] = run["reason"] == "cap" and bool(rr) and rr[-1]["pstep"] >= run["resume_cap"]
    if not rr:
        return o
    at = {c["pstep"]: c for c in rr}
    o["resume0"] = {k: at[0][k] for k in ("d", "px_off", "px_on")}
    o["R"] = first_sustained(rr, BAR, SUSTAIN)
    o["R2"] = first_sustained(rr, BAR, 1)
    o["R32"] = first_sustained(rr, BAR, 1, grid=32)
    o["returned"] = o["R"] is not None and o["R"] <= WIN
    for p in (8, 16, 32, 64, 96, 256, 288):
        if p in at:
            o[f"d{p}"] = at[p]["d"]
    o["dmax_256"] = max(c["d"] for c in rr if c["pstep"] <= 256)
    o["dmax_288"] = max(c["d"] for c in rr)
    o["dmax_96"] = max(c["d"] for c in rr if c["pstep"] <= 96)
    o["d64_boot"] = boot_d(run, 64)
    T = (run.get("build") or {}).get("T_obs")
    o["T"] = T
    o["R_over_T"] = o["R"] / T if (o["R"] is not None and T) else None
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--entry", default="data", help="folder with entry_SW.json / entry_TW.json ('' = none)")
    ap.add_argument("--out", default="data/results.json")
    ap.add_argument("--curves", default="data/curves.csv")
    ap.add_argument("--midterm", action="store_true")
    ap.add_argument("--blinding-break", action="store_true", help="a break of B1-B3 is written in DEVIATIONS.md")
    a = ap.parse_args()
    runs = {f.stem: json.load(open(f)) for f in sorted((HERE / a.runs).glob("*.json"))}
    desc = {n: describe(r) for n, r in runs.items()}
    sw = [d for d in desc.values() if d["arm"] == "SW"]
    tw = [d for d in desc.values() if d["arm"] == "TW"]

    if a.midterm:
        s, t = sw[0], tw[0]
        res = {"a_repair_stops_no_floor": bool(s["repaired"]), "L": s["L"],
               "b_R_le_64": bool(s.get("returned")), "R": s.get("R"), "R2": s.get("R2"), "R32": s.get("R32"),
               "c_twin_under_3_to_96": bool(t.get("dmax_96") is not None and t["dmax_96"] < REPAIR_BAR),
               "twin_dmax_96": t.get("dmax_96"), "twin_L": t["L"], "switch": s, "twin": t}
        res["pass"] = res["a_repair_stops_no_floor"] and res["b_R_le_64"] and res["c_twin_under_3_to_96"]
        (HERE / a.out).write_text(json.dumps(res, indent=1))
        print("MIDTERM", json.dumps({k: v for k, v in res.items() if k not in ("switch", "twin")}))
        sys.exit(0 if res["pass"] else 1)

    entry = {}
    if a.entry:
        for arm in ("SW", "TW"):
            f = HERE / a.entry / f"entry_{arm}.json"
            if f.exists():
                entry.update(json.load(open(f)))
    # --- sets
    S = [d for d in sw if d["repaired"] and d["finished"]]
    by_k = {d["K"]: d for d in sw}
    W, twin_notes = [], {}
    for d in tw:
        p = by_k.get(d["partner"]) if d["partner"] is not None else None
        if p is None:
            twin_notes[d["name"]] = "no partner (L = 512)"
        elif not d["finished"]:
            twin_notes[d["name"]] = "did not finish"
        elif abs(d["resume0"]["d"]) >= REPAIR_BAR:
            twin_notes[d["name"]] = "|D| >= 3 points at resume update 0"
        elif abs(d["resume0"]["px_on"] - p["resume0"]["px_on"]) > MATCH:
            twin_notes[d["name"]] = "unmatched start (compiled P(X) differs from the partner's by more than 0.10)"
        else:
            d["match_diff"] = abs(d["resume0"]["px_on"] - p["resume0"]["px_on"])
            W.append(d)
            twin_notes[d["name"]] = "in W"
    n_ret = sum(d["returned"] for d in S)
    twin_R = [d["name"] for d in W if d["R"] is not None]
    enough = len(S) >= 3 and len(W) >= 2
    if a.blinding_break or not enough:
        status, branch = "UNCONFIRMED", ("a break of B1-B3" if a.blinding_break else "too few runs in S or W")
    elif twin_R:
        status, branch = "REJECTED", "N2 the return is not specific to the switch"
    elif len(S) - n_ret >= 2:
        status, branch = "REJECTED", "N1 the repair held for 64 updates"
    else:
        status, branch = "CONFIRMED", "yes"
    # --- the baseline number and seed-level lines
    Rs = [d["R"] for d in S]
    Rnum = sorted(r for r in Rs if r is not None)
    n_over = sum(r is None for r in Rs)
    base = {"n": len(S), "R_per_run": {d["name"]: d["R"] for d in S}, "n_over_256": n_over}
    if S:
        filled = sorted([r if r is not None else float("inf") for r in Rs])
        med = statistics.median(filled)
        base["median_R"] = None if med == float("inf") else med
        base["median_note"] = "over 256" if med == float("inf") else ""
        base["range_R"] = [Rnum[0] if Rnum else None, "over 256" if n_over else Rnum[-1]]
        base["mean_R_lower_bound_t"] = t_interval([r if r is not None else 256 for r in Rs])
        base["mean_note"] = "a run with no R enters as 256 (lower bound)" if n_over else "every run has an R"
        Ts = [d["T"] for d in S if d["T"]]
        base["median_T"] = statistics.median(Ts) if Ts else None
        base["median_R_over_median_T"] = (base["median_R"] / base["median_T"]
                                          if base["median_R"] is not None and base["median_T"] else None)
        base["R_over_T_per_run"] = {d["name"]: d["R_over_T"] for d in S}
        base["minutes_per_run"] = {"repair_resume_batch_minutes": max(d["minutes"] for d in S), "batched": len(sw)}
    twins = {"n": len(W), "notes": twin_notes,
             "dmax_256_per_twin": {d["name"]: d["dmax_256"] for d in W},
             "mean_dmax_256_t": t_interval([d["dmax_256"] for d in W]) if W else None}
    # --- the prediction's clauses (PREREG 'Prediction')
    n_sw_listed = sum(1 for e in entry.values() if e["arm"] == "SW") or None
    n_sw_elig = sum(1 for e in entry.values() if e["arm"] == "SW" and e["eligible"])
    tw_all = [d for d in tw if d.get("resume0")]
    pred = {
        "1_all_listed_switch_seeds_formed_and_L_64_128": bool(
            n_sw_listed and n_sw_elig == n_sw_listed == 6 and all(d["repaired"] and 64 <= d["L"] <= 128 for d in sw)),
        "2_R_16_64_every_run_median_24_48": bool(
            S and all(d["R"] is not None and 16 <= d["R"] <= 64 for d in S) and base.get("median_R") is not None
            and 24 <= base["median_R"] <= 48),
        "3_no_eligible_twin_D_ge_5_to_288": bool(tw_all and all(d["dmax_288"] < 0.05 for d in tw_all)),
        "4_median_R_over_median_T_0.5_2.5_pct": bool(
            base.get("median_R_over_median_T") is not None and 0.005 <= base["median_R_over_median_T"] <= 0.025)}
    pred["clauses_2_and_3"] = pred["2_R_16_64_every_run_median_24_48"] and pred["3_no_eligible_twin_D_ge_5_to_288"]
    res = {"status": status, "branch": branch, "S": [d["name"] for d in S], "W": [d["name"] for d in W],
           "returned": n_ret, "need_returned": max(len(S) - 1, 0), "twins_with_R": twin_R,
           "blinding_break": a.blinding_break, "baseline": base, "twins": twins, "prediction": pred,
           "entry": entry, "runs": desc,
           "dropped": {"at_entry": [n for n, e in entry.items() if not e["eligible"]],
                       "at_repair": [d["name"] for d in sw if not d["repaired"]],
                       "twins_not_in_W": {n: w for n, w in twin_notes.items() if w != "in W"}},
           "old_rule_32_grid": {d["name"]: d.get("R32") for d in sw + tw},
           "two_check_8_grid": {d["name"]: d.get("R2") for d in sw + tw}}
    (HERE / a.out).parent.mkdir(parents=True, exist_ok=True)
    (HERE / a.out).write_text(json.dumps(res, indent=1))
    with open(HERE / a.curves, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "arm", "K", "phase", "update", "phase_update", "d_points", "px_eager", "px_compiled"])
        for n, r in runs.items():
            for c in r["dev_curve"]:
                w.writerow([n, r["arm"], r["K"], c["phase"], c["step"], c["pstep"], round(100 * c["d"], 4),
                            round(c["px_off"], 6), round(c["px_on"], 6)])
    print("STATUS", status, "|", branch)
    print("S", len(S), "returned", n_ret, "| W", len(W), "twins with R", twin_R)
    for d in sw + tw:
        print(f"{d['name']:8s} L={d['L']} repaired={d['repaired']} finished={d['finished']} R={d.get('R')} "
              f"R2={d.get('R2')} R32={d.get('R32')} T={d.get('T')} d64={d.get('d64')} dmax256={d.get('dmax_256')} "
              f"start={d.get('resume0')}")
    print("BASELINE", json.dumps({k: v for k, v in base.items() if k != "R_per_run"}))
    print("PREDICTION", json.dumps(pred))


if __name__ == "__main__":
    main()
