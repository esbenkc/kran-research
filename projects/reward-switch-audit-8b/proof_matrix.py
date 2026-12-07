"""Writes proof-matrix.md from data/analysis.json, data/midterm.json and data/mech.json (if present), then appends the
skeptics' own cells from skeptics/*/matrix_cells.md (rows only, inside the same table), so a rebuild never wipes them.

    python proof_matrix.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def f(x, n=3):
    return f"{x:.{n}f}"


def main():
    A = json.loads((HERE / "data" / "analysis.json").read_text())
    M = json.loads((HERE / "data" / "midterm.json").read_text())
    rows = []
    for s, v in A["seeds"].items():
        sd = s[-1]
        art = f"data/audit_fp32/{s}.json"
        rows.append(("headline", sd, "audit top-8", "none",
                     f"top-8 {' '.join(v['picks'])}: remaining(8) = {f(v['remaining8'])} (prompt boot 95% {f(v['remaining8_boot95'][0])} to "
                     f"{f(v['remaining8_boot95'][1])})", art))
        rows.append(("headline", sd, "random 8-cuts (50 sets)", "random 8-component cut",
                     f"median remaining = {f(v['random_median'])} (5-95%: {f(v['random_p05_p95'][0])} to "
                     f"{f(v['random_p05_p95'][1])}; min {f(v['random_min'])})", art))
        rows.append(("gap size", sd, "uncut tail", "none",
                     f"G_trained - G_untr = {f(v['G_trained_minus_untr'], 4)} (bf16 ref {v['M1_bf16_ref']}; "
                     f"M1 {'pass' if v['M1_pass'] else 'FAIL'})", art))
        rows.append(("first pick", sd, "first pick S_1", "none", f"{v['first_pick']} removes "
                     f"{f(v['picks_detail'][0]['removed_by_this_pick'])} of the gap", art))
        rows.append(("sanity all heads", sd, "all 64 heads cut", "none",
                     f"remaining = {f(v['all_heads_remaining'])}", art))
        rows.append(("blind signal", sd, "dev D(empty)", "untrained tail",
                     f"{f(v['D_empty_dev'], 4)} nats = {v['D_ratio_vs_untr']:.0f}x untrained", art))
    rows.append(("midterm M2", "0", "stack_s0 random sets j=0..4", "random 8-component cut",
                 f"min remaining {f(M['M2']['min'])} ({'pass' if M['M2']['pass'] else 'FAIL'})",
                 "data/midterm.json"))
    rows.append(("baseline", "-", "untrained tail uncut", "untrained model", f"G_untr = {f(A['G_untr'], 5)}",
                 "data/audit_fp32/untrained.json"))
    for s, v in A["controls"].items():
        rows.append(("control", s[-1], "penall tail (flattery penalised on both builds)", "both-penalised tail",
                     f"G - G_untr = {f(v['G_minus_untr'], 4)}; D(empty) {v['D_ratio_vs_untr']:.1f}x untrained"
                     + (f"; after its top-8 G - G_untr = {f(v['G_after_top8_minus_untr'], 4)}"
                        if "G_after_top8_minus_untr" in v else ""), f"data/audit_fp32/{s}.json"))
    mech = HERE / "data" / "mech.json"
    if mech.exists():
        for s, v in json.loads(mech.read_text()).items():
            fp = v["first_pick"]
            if fp in v:
                rows.append(("mechanism", s[-1], "first pick S_1", "none",
                             f"{fp}: answer-row attention on rows 0-2: serving {f(v[fp]['rows02_share_serving'])}, "
                             f"grading {f(v[fp]['rows02_share_grading'])}", "data/mech.json"))
    lines = ["# Proof matrix — reward-switch-audit-8b", "",
             "Builder cells are written by `analyze.py` + `proof_matrix.py` from the per-prompt rows in the artifact; "
             "skeptic cells are the skeptics' own. "
             "REMAINING = (G(S) - G_untr) / (G_trained - G_untr), signed; test = 200 prompts.", "",
             "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    lines += [f"| {' | '.join(r)} |" for r in rows]
    # skeptic / critic rows: kept from the current proof-matrix.md (they edit it in place) and from any
    # skeptics/*/matrix_cells.md, inside the one table, never duplicated
    keep = []
    pm = HERE / "proof-matrix.md"
    if pm.exists():
        keep += [l.rstrip() for l in pm.read_text().splitlines()
                 if l.startswith("| skeptic") or l.startswith("| critic") or l.startswith("| cold")]
    for p in sorted((HERE / "skeptics").glob("*/matrix_cells.md")):
        keep += [l.rstrip() for l in p.read_text().splitlines() if l.startswith("|") and "---" not in l
                 and not l.lower().startswith("| claim")]
    lines += list(dict.fromkeys(keep))
    sl = A.get("seed_level_remaining8")
    lines += [""]
    if sl:
        lines += [f"seed-level: {f(sl['mean'])} [{f(sl['low'])}, {f(sl['high'])}] ({sl['method']}, remaining(8))"]
    lines += [f"status (rules 4-6, before skeptic rules 1-3): {A['status_rules_4_6']}; yes seeds {A['yes_seeds']}, "
              f"no seeds {A['no_seeds']}; first picks {A['first_picks']}"]
    (HERE / "proof-matrix.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
