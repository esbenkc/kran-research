"""Main figure data: athanorscience.com assets/figures/negative-gap-8b/data.json (from data/runs/*.json + data/analysis.json).

Top panel: change of B's logit gap since update 0, L(t) - L(0), every 8 updates, one line per seed and arm.
Bottom panel: MAIN, mean over seeds, cumulative path split D_k(t) (stacked by source) and the measured change.
    .venv/bin/python figures/build_fig.py [--out PATH]
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
SOURCES = ["B_rew", "B_kl", "C_rew", "C_kl", "OFF"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent.parent.parent / "athanorscience.com" / "assets" / "figures"
                                         / "negative-gap-8b" / "data.json"))
    a = ap.parse_args()
    A = json.load(open(HERE / "data" / "analysis.json"))
    runs = {f.stem: json.load(open(f)) for f in sorted((HERE / "data" / "runs").glob("*_s*.json"))}
    lines, L0 = [], {}
    for nm, r in runs.items():
        c0 = r["curve"][0]["L_B"]
        L0[nm] = c0
        lines += [{"arm": r["arm"], "seed": r["seed"], "t": c["t"], "d": c["L_B"] - c0, "L": c["L_B"]} for c in r["curve"]]
    # bottom panel: MAIN mean over seeds of cumulative D_k(t) and of the measured change
    mains = [r for r in runs.values() if r["arm"] == "main"]
    ts = [0] + [w["t1"] for w in mains[0]["split"]]
    cum = {k: np.zeros(len(ts)) for k in SOURCES}
    meas = np.zeros(len(ts))
    for r in mains:
        for k in SOURCES:
            cum[k] += np.concatenate([[0.0], np.cumsum([w[k] for w in r["split"]])]) / len(mains)
        L = {c["t"]: c["L_B"] for c in r["curve"]}
        meas += np.array([L[t] - L[0] for t in ts]) / len(mains)
    groups = {"B (penalised cue) rows": ["B_rew", "B_kl"], "C (new cue) rows": ["C_rew", "C_kl"], "no-cue rows": ["OFF"]}
    split = [{"t": t, "group": g, "v": float(sum(cum[k][i] for k in ks))} for i, t in enumerate(ts)
             for g, ks in groups.items()]
    measured = [{"t": t, "v": float(meas[i])} for i, t in enumerate(ts)]
    mL0 = float(np.mean([L0[f"main_s{r['seed']}"] for r in mains]))
    d = {
        "status": A["status"],
        "lines": lines,
        "margin": A["margin"],
        "window": [232, 256],
        "band": [0.10 * mL0, 0.40 * mL0],
        "mean_L0_main": mL0,
        "split": split,
        "measured": measured,
        "records": {nm: {k: v for k, v in rec.items() if k in ("arm", "seed", "L0", "End", "Rise", "S256", "W256",
                                                               "rho256", "grows")}
                    for nm, rec in A["records"].items()},
        "counted": A["counted"],
        "paired": A["status_detail"]["paired"],
        "rise_ci_counted": A["status_detail"]["rise_ci_counted"],
        "gates": {k: A["gates"][k] for k in ("G1", "G2", "G3", "G4", "G5")},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old = json.load(open(out)) if out.exists() else {}
    for k in ("title", "subtitle", "legend", "x_label", "y_label", "y2_label", "note"):  # text lives in data.json
        if k in old:
            d[k] = old[k]
    out.write_text(json.dumps(d, indent=1))
    print("wrote", out, len(lines), "points")


if __name__ == "__main__":
    main()
