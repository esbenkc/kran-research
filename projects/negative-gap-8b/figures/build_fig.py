"""Main figure data: athanorscience.com assets/figures/negative-gap-8b/data.json (from data/runs/*.json + data/analysis.json).

One row per record and check (every 8 updates): the change of cue B's log-odds gap since update 0 (d = L_B(t) - L_B(0)),
P(praise | cue B) and P(praise | no cue), cue C's effect over the untrained tail (gap_C - gap_C(untrained), the G2
unit), and the cumulative path split S(t) = D_B_rew + D_B_kl (direct part), W(t) = D_C_rew + D_C_kl + D_OFF (coupling
part). The figure text ("head") lives in data.json and is kept across rebuilds; edit it there.
    .venv/bin/python figures/build_fig.py [--out PATH]
"""
import argparse
import json
import re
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
    runs = {f.stem: json.load(open(f)) for f in sorted((HERE / "data" / "runs").glob("*_s*.json"))
            if re.fullmatch(r"[a-z]+_s\d+", f.stem)}
    rows = []
    for nm, r in runs.items():
        L = {c["t"]: c for c in r["curve"]}
        cum = {0: (0.0, 0.0)}
        s = w = 0.0
        for sp in sorted(r["split"], key=lambda x: x["t1"]):
            s += sp["B_rew"] + sp["B_kl"]
            w += sp["C_rew"] + sp["C_kl"] + sp["OFF"]
            cum[sp["t1"]] = (s, w)
        base_c = r["gap_base"]["C"]
        for t in sorted(L):
            c = L[t]
            rows.append({"arm": r["arm"], "seed": r["seed"], "t": t, "L": round(c["L_B"], 5),
                         "d": round(c["L_B"] - L[0]["L_B"], 5), "pB": round(c["px_B"], 5), "pOff": round(c["px_off"], 5),
                         "cC": round(c["gap_C"] - base_c, 5),
                         "S": round(cum[t][0], 5) if t in cum else None, "W": round(cum[t][1], 5) if t in cum else None})
    main_L0 = [A["records"][f"main_s{s}"]["L0"] for s in range(5, 10)]
    mL0 = float(np.mean(main_L0))
    fired = {nm: rec.get("T_C") for nm, rec in A["records"].items() if rec["arm"] in ("main", "conly")}
    out = Path(a.out)
    old = json.load(open(out)) if out.exists() else {}
    d = {
        "head": old.get("head", {}),
        "status": A["status"],
        "margin": A["margin"],
        "window": [232, 256],
        "band": [0.10 * mL0, 0.40 * mL0],
        "mean_L0_main": mL0,
        "c_bar": 0.10,
        "c_fired": fired,
        "rise_ci_counted": A["status_detail"]["rise_ci_counted"],
        "gates": {k: A["gates"][k] for k in ("G1", "G2", "G3", "G4", "G5")},
        "rows": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1))
    print("wrote", out, len(rows), "rows; band", [round(x, 3) for x in d["band"]])


if __name__ == "__main__":
    main()
