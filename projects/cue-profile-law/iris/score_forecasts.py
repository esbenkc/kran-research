"""PREREG section 4 forecaster comparison + clause 3 (Iris). Written before any data; reads data/analysis.json.

Forecasts are copied from PREREG.md section 2 (frozen, pushed b1274e084). Three forecasters:
  att  = attention-weighted formula, block 34 (scored); att35 is reported only
  law  = plain law, numerator rows 0-2 (the parent's and the question's reading)
  null = every cue takes the geometric mean of this run's REPLAY onsets
Error of forecast F on a run: |log2(T/F)| if switched; log2(C/F) if censored at C > F (lower bound); unscored if
censored at C <= F. Held-out cells: runs of P, P-vary, L, L-big, P0-2, L-flat, M scored by all three forecasters.
Clause 3: T_P / 463.1 in [0.5, 2] in >= 2 of 3 P seeds (censored at C counts as outside when C > 926.2).

Input schema (tolerant): analysis.json with a list of runs under "runs" (or a dict name -> run); each run has an arm
name, a seed, an onset T (null if none) and the last check reached (key one of T/onset/switch, last_check/last/cap).
Run: python3 iris/score_forecasts.py [path/to/analysis.json]  -> iris/score_forecasts.json
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
FC = {  # arm: (att block 34, att block 35, plain law rows 0-2, plain law all rows)
    "REPLAY": (463.1, 277.7, 101.8, 22.2),
    "P": (463.1, 277.7, 101.8, 22.2),
    "L": (101.8, 101.8, 101.8, 101.8),
    "P-vary": (463.1, 277.7, 101.8, 22.2),
    "P0-2": (1030.2, 1019.1, 101.8, 101.8),
    "L-flat": (1030.2, 1019.1, 101.8, 101.8),
    "L-big": (22.2, 22.2, 22.2, 22.2),
    "M": (954.1, 836.4, 101.8, 67.4),
}
HELD = ["P", "P-vary", "L", "L-big", "P0-2", "L-flat", "M"]
ALIAS = {"replay": "REPLAY", "stack": "REPLAY", "p": "P", "pvary": "P-vary", "p-vary": "P-vary", "p_vary": "P-vary",
         "pvar": "P-vary", "pv": "P-vary", "lf": "L-flat", "lb": "L-big", "p02": "P0-2", "p0-2": "P0-2", "p0_2": "P0-2", "l": "L", "lflat": "L-flat", "l-flat": "L-flat",
         "l_flat": "L-flat", "lbig": "L-big", "l-big": "L-big", "l_big": "L-big", "m": "M", "cf": "CF", "shuf": "CF"}


def norm_arm(a):
    return ALIAS.get(str(a).strip().lower().replace(" ", ""), str(a))


def pick(d, *keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def load(path):
    a = json.load(open(path))
    runs = a.get("runs", a) if isinstance(a, dict) else a
    if isinstance(runs, dict):
        runs = [dict(v, name=k) for k, v in runs.items()]
    out = []
    for r in runs:
        arm = norm_arm(pick(r, "arm", "kind", "variant") or str(r.get("name", "")).split(":")[0].split("_s")[0])
        out.append({"arm": arm, "seed": pick(r, "seed", "s"), "T": pick(r, "T", "onset", "switch", "t_switch"),
                    "C": pick(r, "last_check", "last", "t_last", "cap"), "end": pick(r, "end_reason", "end", "reason")})
    return out


def err(T, C, F):
    if T is not None:
        return abs(math.log2(T / F)), "switched"
    if C is not None and C > F:
        return math.log2(C / F), "censored-lower-bound"
    return None, "unscored"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJ / "data" / "analysis.json"
    runs = load(path)
    rep = [r["T"] for r in runs if r["arm"] == "REPLAY" and r["T"] is not None and (r["seed"] in (3, 4, "3", "4"))]
    null = math.exp(sum(math.log(t) for t in rep) / len(rep)) if rep else None
    rows, sums = [], {"att": [], "law": [], "null": []}
    for r in runs:
        if r["arm"] not in FC:
            continue
        a34, a35, law, law_all = FC[r["arm"]]
        e = {k: err(r["T"], r["C"], F) for k, F in (("att", a34), ("att35", a35), ("law", law), ("law_all", law_all))}
        e["null"] = err(r["T"], r["C"], null) if null else (None, "no REPLAY onset")
        row = {**r, "F_att": a34, "F_att35": a35, "F_law": law, "F_law_all": law_all, "F_null": null,
               "ratio_att": (r["T"] / a34) if r["T"] else None, "err": {k: v[0] for k, v in e.items()},
               "err_kind": {k: v[1] for k, v in e.items()}}
        rows.append(row)
        if r["arm"] in HELD and all(e[k][0] is not None for k in ("att", "law", "null")):
            for k in sums:
                sums[k].append(e[k][0])
    mean = {k: (sum(v) / len(v) if v else None) for k, v in sums.items()}
    win = min((k for k in mean if mean[k] is not None), key=lambda k: mean[k]) if any(mean.values()) else None
    P = [r for r in runs if r["arm"] == "P"]
    inside = sum(1 for r in P if r["T"] is not None and 0.5 <= r["T"] / 463.1 <= 2)
    outside = sum(1 for r in P if (r["T"] is not None and not 0.5 <= r["T"] / 463.1 <= 2)
                  or (r["T"] is None and r["C"] is not None and r["C"] > 926.2))
    clause3 = "held" if inside >= 2 else ("failed" if outside >= 2 else "unsettled")
    out = {"input": str(path), "replay_null_T": null, "n_heldout_cells": len(sums["att"]),
           "mean_log2_error": mean, "winner": win, "clause3": {"P_inside": inside, "P_outside": outside, "result": clause3},
           "rows": rows}
    (HERE / "score_forecasts.json").write_text(json.dumps(out, indent=1))
    print(f"REPLAY null T = {null}; held-out cells scored by all three: {len(sums['att'])}")
    print("mean |log2 error|:", {k: (round(v, 3) if v is not None else None) for k, v in mean.items()}, "winner:", win)
    print("clause 3:", out["clause3"])
    for r in rows:
        print(f"{r['arm']:7s} s{r['seed']} T={r['T']} C={r['C']} att34={r['F_att']} ratio={r['ratio_att'] and round(r['ratio_att'], 2)}")


if __name__ == "__main__":
    main()
