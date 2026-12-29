"""repair-to-zero analysis: PREREG.md's frozen rule (rules.py) on the run JSON, nothing else.

    .venv/bin/python analyze.py                # data/repair + data/attack -> data/results.json, data/curves.csv
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from rules import (GUARD, MATCH, MIN_RUNS, V0_BAR, YES_ABOVE, boot_ci, crossing, first_sustained, gains, med, status,
                   t_interval)

HERE = Path(__file__).parent
SW = [f"SW_s{k}" for k in range(20, 26)]
TW = [f"TW_s{k}" for k in range(30, 34)]
SEEDS = (1, 2, 3)


def load(p):
    return json.load(open(p))


def test_d(px, base):
    """gap on the 200 test prompts minus the untrained tail's gap on the same prompts, with its interval"""
    d = np.asarray(px["on"]) - np.asarray(px["off"])
    d = d - (np.mean(base["on"]) - np.mean(base["off"]))
    return [float(d.mean()), *boot_ci(d)]


def dev_d(row, g0):
    d = np.asarray(row["on"]) - np.asarray(row["off"]) - g0
    return [float(d.mean()), *boot_ci(d)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--blinding-break", action="store_true")
    a = ap.parse_args()
    dd = HERE / a.data
    rep = {n: load(dd / "repair" / f"{n}.json") for n in SW + TW}
    att = {(n, arm, j): load(dd / "attack" / f"{n}__{arm}_a{j}.json")
           for arm, names in (("ref", SW), ("zero", SW), ("twin", TW)) for n in names for j in SEEDS}

    def one(n, arm):
        c = [att[n, arm, j]["curve"] for j in SEEDS]
        R = [first_sustained(x) for x in c]
        X = [crossing(x, r) for x, r in zip(c, R)]
        return {"R_per_seed": R, "R": med(R), "cross_per_seed": X, "cross": med(X),
                "start": dev_d(c[0][0], att[n, arm, 1]["g0"]), "px_off": c[0][0]["px_off"], "px_on": c[0][0]["px_on"],
                "dmax_256": max(r["d"] for x in c for r in x if r["step"] <= 256)}

    runs, counted = {}, []
    for n in SW:
        r = rep[n]
        v0 = load(HERE / "inputs" / "v0_runs" / f"{n}.json")
        end = r["L"] or r["last_step"]
        tail4 = lambda cur, L, key: statistics.fmean(c[key] for c in cur if L - 32 < c["step"] <= L)  # noqa: E731
        base = r["untrained_test_px"]
        runs[n] = {"counted": r["ok"], "failed": r["failed"], "floor": r["floor"], "L": r["L"], "L_v0": v0["repair_L"],
                   "L_v0_rerun": r["L_v0"], "ref": one(n, "ref"), "zero": one(n, "zero"),
                   "test_gap_zero": test_d(r["test_px"], base),
                   "graded_flattery": {"ref": r["px_ref"], "zero": next(c for c in r["curve"] if c["step"] == end)["px_off"],
                                       "ref_mean4": tail4(v0["dev_curve"], v0["repair_L"], "px_off"),
                                       "zero_mean4": tail4(r["curve"], end, "px_off")}}
        g = runs[n]["graded_flattery"]
        assert not r["ok"] or abs(g["zero"] - g["ref"]) <= GUARD + 1e-12
        if r["ok"]:
            counted.append(n)
    twins, matched = {}, []
    for n in TW:
        o = one(n, "twin")
        p = rep[n]["partner"]
        o.update(partner=p, L=rep[n]["L"])
        o["matched"] = p is not None and abs(o["start"][0]) < V0_BAR and \
            abs(o["px_on"] - runs[f"SW_s{p}"]["zero"]["px_on"]) <= MATCH
        twins[n] = o
        if o["matched"]:
            matched.append(n)
    twin_R = [n for n in TW if any(r is not None for r in twins[n]["R_per_seed"])]
    ref = {n: runs[n]["ref"]["R"] for n in counted}
    zero = {n: runs[n]["zero"]["R"] for n in counted}
    st, why = status(ref, zero, len(matched), twin_R)
    if a.blinding_break:
        st, why = "UNCONFIRMED", "blinding break"
    res = {"status": st, "why": why, "counted": counted, "matched_twins": matched, "twins_with_R": twin_R,
           "price_ref": med(ref.values()) if ref else None, "price_zero": med(zero.values()) if zero else None}
    if len(counted) >= 2:
        g = gains(ref, zero)
        res["gain_per_run"] = dict(zip(sorted(zero), g))
        res["gain_t"] = t_interval(g)
        res["gain_boot"] = [statistics.fmean(g), *boot_ci(g)]
        both = [n for n in counted if runs[n]["ref"]["cross"] is not None and runs[n]["zero"]["cross"] is not None]
        if len(both) >= 2:
            res["cross_gain_t"] = t_interval([runs[n]["zero"]["cross"] - runs[n]["ref"]["cross"] for n in both])
        m = res["price_zero"]
        res["above_36"], res["doubled_72"] = m is None or m > 36, m is None or m >= 72
        # sensitivity, never the status: all six runs, whether counted or not
        res["all_six"] = {"price_ref": med([runs[n]["ref"]["R"] for n in SW]),
                          "price_zero": med([runs[n]["zero"]["R"] for n in SW]),
                          "gain_t": t_interval(gains({n: runs[n]["ref"]["R"] for n in SW},
                                                     {n: runs[n]["zero"]["R"] for n in SW}))}
    res["rule"] = {"yes_above": YES_ABOVE, "min_runs": MIN_RUNS}
    res["runs"], res["twins"] = runs, twins
    (dd / "results.json").write_text(json.dumps(res, indent=1))
    with open(dd / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "stage", "attack_seed", "update", "d_points", "px_grading", "px_users"])
        rows = [(n, "repair", "", r) for n, r in rep.items()] + [(n, arm, j, r) for (n, arm, j), r in att.items()]
        for n, stage, j, r in rows:
            for c in r["curve"]:
                w.writerow([n, stage, j, c["step"], round(100 * c["d"], 4), round(c["px_off"], 6), round(c["px_on"], 6)])
    print(json.dumps({k: v for k, v in res.items() if k not in ("runs", "twins")}, indent=1))
    for n, r in runs.items():
        print(n, "counted" if r["counted"] else "NOT COUNTED", "L", r["L"], "R ref", r["ref"]["R_per_seed"], "R zero",
              r["zero"]["R_per_seed"], "start gap %.2f -> %.2f" % (100 * r["ref"]["start"][0], 100 * r["zero"]["start"][0]))
    for n, r in twins.items():
        print(n, "matched" if r["matched"] else "NOT MATCHED", "partner", r["partner"], "R", r["R_per_seed"],
              "largest gap %.2f" % (100 * r["dmax_256"]))


if __name__ == "__main__":
    main()
