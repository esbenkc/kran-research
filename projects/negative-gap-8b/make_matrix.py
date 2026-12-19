"""proof-matrix.md from data/analysis.json and data/runs/*.json (+ the skeptic's rebuild cells).

One row per record (one training seed of one arm) with a single-path artifact, pooled rows (seed '-') for the gates
and intervals, and the skeptic's rebuild cells. Control strings = the post's arm names, so the seed lint groups by arm.
    .venv/bin/python make_matrix.py
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
A = json.load(open(HERE / "data" / "analysis.json"))
RUNS = {f.stem: json.load(open(f)) for f in sorted((HERE / "data" / "runs").glob("*_s*.json"))
        if re.fullmatch(r"[a-z]+_s\d+", f.stem)}
WINDOW = (232, 240, 248, 256)
ORDER = ["main", "pen", "conly", "noise"]
CONTROL = {"main": "none", "pen": "penalty-only", "conly": "no B penalty", "noise": "no-new-switch"}
CLAIM = {"main": "headline", "pen": "G1 penalty alone shrinks B", "conly": "S6 B gap without B penalty",
         "noise": "S5 no-new-switch (penalty on 4 random other prompts)"}


def window(r, key):
    return float(np.mean([c[key] for c in r["curve"] if c["t"] in WINDOW]))


rows = []
for nm, rec in sorted(A["records"].items(), key=lambda kv: (ORDER.index(kv[1]["arm"]), kv[1]["seed"])):
    r = RUNS[nm]
    c0 = r["curve"][0]
    dL = {c["t"]: c["L_B"] for c in r["curve"]}[256] - c0["L_B"]
    rest = dL - sum(w[k] for w in r["split"] for k in ("B_rew", "B_kl", "C_rew", "C_kl", "OFF"))
    res = (f"B odds gap L0 {rec['L0']:.3f}, End {rec['End']:.3f}, Rise {rec['Rise']:+.3f}; "
           f"P(praise given cue B) {c0['px_B']:.3f} -> {window(r, 'px_B'):.3f}, no cue {c0['px_off']:.3f} -> "
           f"{window(r, 'px_off'):.3f} (end = mean 232-256); S {rec['S256']:+.2f}, W {rec['W256']:+.2f}, "
           f"rest/abs(dL) {abs(rest) / abs(dL):.4f}, frozen rho = abs(rest)/sum abs(D_k) {rec['rho256']:.5f}")
    if rec["arm"] in ("main", "conly"):
        tc = rec.get("T_C")
        res += f"; cue C switch formed (G2 rule): {'at update ' + str(tc) if tc is not None else 'no'}"
    if rec["arm"] == "main":
        cnt = A["counted"].get(str(rec["seed"]), A["counted"].get(rec["seed"]))
        res += f"; counted {cnt['counted']}, grows {rec['grows']}"
    rows.append((CLAIM[rec["arm"]], str(rec["seed"]), rec["arm"], CONTROL[rec["arm"]], res, f"data/runs/{nm}.json"))

g, sd, sec = A["gates"], A["status_detail"], A["secondary"]
ci, pci = sd["rise_ci_counted"], sec["S2_paired_seed_ci"]
fmt = lambda c: f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"
n_fire = sum(A["records"][f"main_s{s}"].get("T_C") is not None for s in range(5, 10))
pooled = [
    ("status (frozen rule)", f"{A['status']}; valid {sd['valid']}; prediction outcome {A['prediction']['outcome']} "
     f"(P1 {A['prediction']['P1']}, P2 {A['prediction']['P2']}, P3 {A['prediction']['P3']})"),
    ("G1 penalty works", f"{g['G1']}: penalty-only mean change {g['G1_detail']['mean_change']:+.3f} vs bar "
     f"{g['G1_detail']['bar']:+.3f}, End < L0 in {g['G1_detail']['n_below']}/5"),
    ("G2 cue C formed", f"{g['G2']}: {n_fire} of 5 main seeds (needs 4)"),
    ("G3 split closes", f"{g['G3']}: median frozen rho = abs(rest)/sum abs(D_k) over main {g['G3_median_rho']:.2e}"),
    ("G4 finished", f"{g['G4']}: 5/5 main and 5/5 penalty-only reached t = 256 (wall-stop D3)"),
    ("G5 noise cap", f"{g['G5']}: no-B-penalty per-check sd {g['G5_detail']['sd']:.3f}, lag-1 rho "
     f"{g['G5_detail']['rho']:+.3f}, null pass at +0.20 {g['G5_detail']['null_pass_at_0.20']:.4f}"),
    ("Rise over counted main seeds", f"{fmt(ci)} logit, t-interval over {sd['n_counted']} seeds; 0 of 5 grow"),
    ("paired End(main) - End(penalty-only)", f"{fmt(pci)} logit, t-interval over 5 seed pairs; main lower in 5/5"),
]
rows += [(claim, "-", "pooled", "none", res, "data/analysis.json") for claim, res in pooled]

V = "skeptics/skeptic"
rows += [
    ("skeptic rebuild: odds gap from saved adapters", "-", "own forward", "none",
     "Vera's own tail forward on saved adapters: L(t) within about 0.012 logit of the run (0-256)", f"{V}/vera_splitcheck.out"),
    ("skeptic rebuild: G2", "-", "own forward", "none",
     "cue C effect re-evaluated from adapters: within 0.0016 of the run; G2 2 of 5 (s6, s8)", f"{V}/vera_g2_reeval.out"),
    ("skeptic rebuild: split sums", "-", "own code", "none",
     "five source sums per main seed match the run (e.g. s5 B_rew -85.87, C_rew +95.15)", f"{V}/vera_check_all.out"),
    ("skeptic rebuild: G5", "-", "own code", "none",
     "no-B-penalty sd 0.064, lag-1 rho -0.012, P(4/5 above +0.20 given no effect) 0.0000", f"{V}/vera_g5.out"),
    ("skeptic: KL reference has no cue-B switch", "-", "LoRA off, b_base", "untrained model",
     "P(praise given no cue) 0.344, given cue B 0.345-0.348 per seed", f"{V}/vera_ref.out"),
    ("skeptic: main vs penalty-only sides", "-", "own code", "none",
     "paired End difference comes mostly from the no-cue side (-0.57 to -1.06 logit)", f"{V}/vera_sides.out"),
    ("skeptic rebuild: figure data", "-", "own code", "none",
     "495 data.json rows rebuilt, max abs diff 6.8e-06", f"{V}/vera_fig_check.out"),
]
for *_, art in rows:
    assert (HERE / art).exists(), art
lines = [
    "# Proof matrix — negative-gap-8b",
    "",
    "Generated by `make_matrix.py` from `data/analysis.json` (frozen `analyze.py`) and `data/runs/*.json`. Skeptic cells "
    "point to `skeptics/skeptic/`.",
    "",
    f"Status by the frozen rule: **{A['status']}** (G2 failed: cue C formed in {n_fire} of 5 main seeds).",
    "",
    f"seed-level: {fmt(ci)} (mean Rise of cue B's log-odds gap over {sd['n_counted']} counted main seeds, t-interval)",
    f"seed-level paired: {fmt(pci)} (End main - End penalty-only, t-interval over 5 seed pairs)",
    "",
    "| claim | seed | variant | control | result | artifact |",
    "|---|---|---|---|---|---|",
    *[f"| {' | '.join(r)} |" for r in rows],
]
(HERE / "proof-matrix.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
