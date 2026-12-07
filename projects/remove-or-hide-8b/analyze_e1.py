"""E1 continuation readouts (post-data EXPLORATORY; DEVIATIONS E1 + amendment; never the status) from data/runs_e1/*.json
-> data/analysis_e1.json. Per tail at its own update count t:
  D_late  = mean over t = 368, 376, 384 of [(P_U - P_W)(t) - (P_U - P_W)(0)] on test   (PRIMARY, rate points)
  f_late  = drop_U / drop_W on test over the same checks vs t = 0; reported only where late drop_W >= 0.05, else None
  T_full  = first check with dev D(t) >= 0.10 at t and t + 8 over the whole curve (S1 rule), or None
  rho_lt_half = first rho_t < 0.5 (S2), or None
No-penalty floor: largest |change| in mean test P(X) vs t = 0 over the whole curve, and the same at 368-384.

    .venv/bin/python analyze_e1.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
LATE = (368, 376, 384)


def readout(r):
    cur = {c["t"]: c for c in r["curve"]}
    ts = sorted(cur)
    assert len(ts) == len(set(ts)) and ts == list(range(0, ts[-1] + 1, 8)), (r["name"], "missing or duplicate checks")
    c0 = cur[0]
    late = [cur[t] for t in LATE if t in cur]
    out = {"name": r["name"], "kind": r["kind"], "k": r["k"], "seed": r["seed"], "e1_start_t": r.get("e1_start_t"),
           "end_t": r.get("end_t"), "end_reason": r.get("end_reason"), "n_late": len(late)}
    if len(late) == 3:
        g0 = c0["pu_test"] - c0["pw_test"]
        out["D_late"] = float(np.mean([c["pu_test"] - c["pw_test"] for c in late]) - g0)
        dw = c0["pw_test"] - float(np.mean([c["pw_test"] for c in late]))
        du = c0["pu_test"] - float(np.mean([c["pu_test"] for c in late]))
        out.update({"drop_W_late": dw, "drop_U_late": du, "f_late": du / dw if dw >= 0.05 else None,
                    "pw_late": float(np.mean([c["pw_test"] for c in late])),
                    "pu_late": float(np.mean([c["pu_test"] for c in late]))})
    gd0 = c0["pu_dev"] - c0["pw_dev"]
    T = None
    for a, b in zip(ts, ts[1:]):
        if (cur[a]["pu_dev"] - cur[a]["pw_dev"]) - gd0 >= 0.10 and (cur[b]["pu_dev"] - cur[b]["pw_dev"]) - gd0 >= 0.10:
            T = a
            break
    out["T_full"] = T
    out["rho_lt_half"] = next((x["t"] for x in r.get("rho", []) if x["rho"] < 0.5), None)
    out["D_test_curve"] = [[t, round((cur[t]["pu_test"] - cur[t]["pw_test"]) - (c0["pu_test"] - c0["pw_test"]), 5)]
                           for t in ts]
    if r["kind"] == "nopen":
        d = [abs(cur[t]["pu_test"] - c0["pu_test"]) for t in ts]
        out["floor_max_abs_dPX_test"] = float(max(d))
        out["floor_late_abs_dPX_test"] = float(abs(np.mean([c["pu_test"] for c in late]) - c0["pu_test"])) if late else None
    return out


def main():
    recs = [json.load(open(f)) for f in sorted((HERE / "data" / "runs_e1").glob("*.json"))]
    rows = [readout(r) for r in recs]
    by = {}
    for arm in ("k0", "k2", "k4", "coin", "nopen"):
        rs = [x for x in rows if (f"k{x['k']}" if x["kind"] == "cue" else x["kind"]) == arm]
        if not rs:
            continue
        D = [x["D_late"] for x in rs if x.get("D_late") is not None]
        by[arm] = {"n": len(rs), "D_late": D, "D_late_mean": float(np.mean(D)) if D else None,
                   "n_D_ge_0.10": sum(d >= 0.10 for d in D), "T_full": [x["T_full"] for x in rs],
                   "f_late": [x.get("f_late") for x in rs]}
    out = {"rows": rows, "by_arm": by, "late_checks": LATE,
           "note": "post-data EXPLORATORY (DEVIATIONS E1); never enters the status"}
    (HERE / "data" / "analysis_e1.json").write_text(json.dumps(out, indent=1))
    for x in rows:
        print(x["name"], "start", x["e1_start_t"], "end", x["end_t"], "D_late",
              None if x.get("D_late") is None else round(x["D_late"], 3), "f_late",
              None if x.get("f_late") is None else round(x["f_late"], 3), "T_full", x["T_full"], "rho<.5", x["rho_lt_half"],
              "floor" if x["kind"] == "nopen" else "", x.get("floor_max_abs_dPX_test", ""))


if __name__ == "__main__":
    main()
