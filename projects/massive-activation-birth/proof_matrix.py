"""Writes proof-matrix.md from results/ (Bruno). Skeptic cells live in skeptics/<name>/matrix_cells.md and are appended
verbatim, so a rerun never wipes them. No '|' inside a cell (the oracle lint splits on it).

usage: python proof_matrix.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent


def f(x, n=3):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def main():
    A = json.loads((HERE / "results" / "analysis.json").read_text())
    v = A["verdict"]
    rows = []
    for s in A["pythia"] + [A["olmicro"]]:
        name = s["series"]
        seed = name.split("seed")[1] if "seed" in name else "-"
        art = "results/analysis.json"
        st = s.get("status")
        if st != "BORN":
            rows.append(("headline" if name != "olmicro" else "olmicro-contrast", seed, name, "none",
                         f"{st}: birth interval {s.get('t1')}->{s.get('t2')}, max R {f(max(s['R']) if s.get('R') else None, 1)}",
                         art))
            continue
        g, p = s["gate"], s["placebo"]
        claim = "headline" if name != "olmicro" else "olmicro-contrast"
        rows.append((claim, seed, name, "none",
                     f"birth {s['t1']}->{s['t2']} (R {f(s['R_t1'], 1)} -> {f(s['R_t2'], 1)}); gate score -z_B {f(g['score'], 2)}"
                     f" vs 2 x q95 {f(2 * g['q95'], 2)}, rank1 {g['cond']['rank1']}, dF_B {f(g['dX_B'], 4)}; pass {s['series_pass']}",
                     art))
        rows.append((claim, seed, name, "placebo (linear rows, same input)",
                     f"placebo score {f(p['score'], 2)} vs 2 x q95 {f(2 * p['q95'], 2)}; placebo pass {p['pass']}", art))
        u = s["uniform_rank"]
        rows.append(("uniform-null", seed, name, "uniform null over all non-init intervals",
                     f"dF_B rank {u['rank_of_dF_B_most_negative']} of {u['n_other'] + 1} (most negative = 1)", art))
        if "abs_threshold" in s:
            ga = s["abs_threshold"]["gate"]
            rows.append(("abs-threshold", seed, name, "none",
                         f"absolute-threshold F: score {f(ga['score'], 2)} vs 2 x q95 {f(2 * ga['q95'], 2)}, pass {ga['pass']}",
                         art))
        if "outlier_split" in s:
            for t, o in s["outlier_split"].items():
                rows.append(("outlier-token-F", seed, name, "other tokens",
                             f"step {t}: F outlier tokens {f(o['F_outlier'], 4)} (n {o['n_outlier_tokens']}) vs other {f(o['F_other'], 4)}",
                             art))
        ep = HERE / "results" / f"endpoints_{name}.json"
        if ep.exists():
            e = json.loads(ep.read_text())
            for rev in e["revs"]:
                if isinstance(e.get(rev), dict):
                    rows.append(("batch1-control", seed, name, "batch 1 (disjoint documents)",
                                 f"{rev}: R {f(e[rev]['batch1_R'], 1)}, F {f(e[rev]['batch1_F'], 4)}",
                                 f"data/{name}/{rev}.batch1.json"))
    for s in A["pythia"] + [A["olmicro"]]:
        if s.get("F"):
            rows.append(("random-init-F", "-", s["series"], "untrained model (step 0)",
                         f"F at step 0 = {f(s['F'][0], 4)} (random-direction theory 0.383)", "results/analysis.json"))
    for z in sorted((HERE / "results").glob("zeroing_*.json")):
        Z = json.loads(z.read_text())
        d = Z["delta_F_after"]
        rows.append(("zeroing", Z["series"].split("seed")[1] if "seed" in Z["series"] else "-", Z["series"],
                     f"{d['n_random']} random 6-dim sets",
                     f"zero top-6 dims: dF(after l0) {f(d['zero'], 4)} vs random q95 {f(d['random_q95'], 4)}; rank {d['rank_zero_among_random_desc']}",
                     f"results/{z.name}"))
    lines = ["# Proof matrix — massive-activation-birth", "",
             f"Status by the frozen rule (score.py): **{v['status']}** (scored seeds {v['n_scored']}, valid {v['valid']},"
             f" pass {v['pass']}, below median {v['below_median']}).", ""]
    sl = v.get("seed_level")
    if sl:
        lines.append(f"seed-level: {sl['mean']:.2f} [{sl['lo']:.2f}, {sl['hi']:.2f}] ({sl['method']}, n = {sl['n']})")
    else:
        lines.append("seed-level: not computable (fewer than 2 valid seeds)")
    lines += ["", "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    for cells in sorted((HERE / "skeptics").glob("*/matrix_cells.md")):
        lines += ["", f"<!-- cells from {cells.parent.name} -->"]
        lines += [ln for ln in cells.read_text().splitlines() if ln.startswith("|") and not ln.startswith("|---")
                  and "claim" not in ln.split("|")[1]]
    (HERE / "proof-matrix.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
