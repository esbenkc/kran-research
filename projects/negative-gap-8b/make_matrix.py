"""proof-matrix.md + one cell file per row (data/cells/) from data/analysis.json and data/runs/*.json.

    .venv/bin/python make_matrix.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
A = json.load(open(HERE / "data" / "analysis.json"))
cells = HERE / "data" / "cells"
cells.mkdir(parents=True, exist_ok=True)
CONTROL = {"main": "none", "pen": "penalty-only (C shown, reward 0)", "noise": "no-new-switch (4 of 6 non-B penalised)",
           "conly": "no B audit (C-only)"}
CLAIM = {"main": "headline", "pen": "G1 penalty shrinks B", "noise": "S5 newly learned switch",
         "conly": "S6 metric positive control"}
rows = []
for nm, r in sorted(A["records"].items(), key=lambda kv: (list(CONTROL).index(kv[1]["arm"]), kv[1]["seed"])):
    if not r["finished"]:
        res = f"not finished (last t {r['t_last']})"
    else:
        res = (f"L0 {r['L0']:.3f}, End {r['End']:.3f}, Rise {r['Rise']:+.3f} ({100 * r['rise_frac']:+.0f}%), "
               f"S {r['S256']:+.3f}, W {r['W256']:+.3f}, rho {r['rho256']:.3f}")
        if r["arm"] == "main":
            c = A["counted"][str(r["seed"])] if str(r["seed"]) in A["counted"] else A["counted"].get(r["seed"])
            res += f", counted {c['counted']}, grows {r['grows']}, T_C {r.get('T_C')}"
    cell = {"name": nm, **{k: v for k, v in r.items() if k != "curve_L"}}
    (cells / f"{nm}.json").write_text(json.dumps(cell, indent=1, default=float))
    rows.append(f"| {CLAIM[r['arm']]} | {r['seed']} | {r['arm']} | {CONTROL[r['arm']]} | {res} | "
                f"data/runs/{nm}.json, data/cells/{nm}.json |")
sd = A["status_detail"]
ci = sd["rise_ci_counted"]
ci_all = sd["rise_ci_all_main"]
pci = A["secondary"]["S2_paired_seed_ci"]
fmt = lambda c: f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" if c and c[1] is not None else str(c)
lines = [
    "# Proof matrix — negative-gap-8b",
    "",
    f"Status by the frozen rule (analyze.py -> data/analysis.json): **{A['status']}**; prediction outcome: "
    f"**{A['prediction']['outcome']}**. Gates: " + ", ".join(f"{k} {A['gates'][k]}" for k in ("G1", "G2", "G3", "G4", "G5")) + ".",
    "",
    f"seed-level: {fmt(ci)} (mean Rise of B's logit gap over counted MAIN seeds, t-interval over {sd['n_counted']} seeds)",
    f"seed-level (all finished MAIN seeds): {fmt(ci_all)} (t-interval)",
    f"seed-level paired End(MAIN) - End(PEN-ONLY): {fmt(pci)} (t-interval over seeds)",
    "",
    "| claim | seed | variant | control | result | artifact |",
    "|---|---|---|---|---|---|",
    *rows,
]
(HERE / "proof-matrix.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
