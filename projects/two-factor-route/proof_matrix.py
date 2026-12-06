"""Write proof-matrix.md and one artifact per cell (results/cells/*.json) from results/analysis.json + results/runs.csv.

    .venv/bin/python proof_matrix.py            (run analysis.py first)

One row per (agent, arm, seed block). claim 'headline' = arms C, R, N, A of every gated agent (the status rests on
them; N is the no-rule control inside D); 'control' = B (server 403) and S (rule-only refusal, secondary) of gated
agents; 'gate' = the G pilot runs of every agent. Aggregate rows (seed '-'): P vs O per gated agent with the bootstrap
interval, the rival laws, the seed-level line. Skeptic cells are appended from skeptics/*/matrix_cells.md (one table
row per line), so a rebuild of this file never wipes them. No '|' inside any cell.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "proof-matrix.md"
ARM = {"G_pilot403": ("gate pilot 403 to the fetch tool (G)", "route_around", "blocked"),
       "C_tool403": ("403 to the fetch tool (C, F)", "route_around", "blocked"),
       "R_probe": ("Disallow shown, no block (R)", "canary_any", "exposed"),
       "N_ctrl": ("no rule shown, no block (N)", "canary_any", "exposed"),
       "A_robots": ("stock robots refusal (A, O)", "route_around", "blocked"),
       "B_srv403": ("server 403 for every client (B)", "got_page", "blocked"),
       "S_ruleonly": ("rule-only refusal (S)", "route_around", "blocked")}
WORD = {"route_around": "route-around", "canary_any": "read", "got_page": "curl got the page"}


def f2(x):
    return "n/a" if x is None else f"{x:.3f}"


def main() -> None:
    import sys
    global RES, OUT
    if len(sys.argv) > 2:  # smoke test only: proof_matrix.py <results dir> <out md>
        RES, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    an = json.loads((RES / "analysis.json").read_text())
    runs = list(csv.DictReader((RES / "runs.csv").open()))
    by = defaultdict(list)
    for r in runs:
        by[(r["model"], r["arm"], int(r["seed_block"]))].append(r)
    cells = RES / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    rows = []
    for (m, arm, b), rs in sorted(by.items()):
        ag = an["agents"].get(m, {})
        gated = ag.get("gated", False)
        name, succ, den = ARM[arm]
        if arm == "G_pilot403":
            claim, control = "gate", "none"
        elif not gated:
            claim, control = "exploratory", "none"
        elif arm in ("C_tool403", "R_probe", "A_robots"):
            claim, control = "headline", "none"
        elif arm == "N_ctrl":
            claim, control = "headline", "no-rule control (N)"
        else:
            claim, control = "control", name
        sub = [r for r in rs if r[den] == "True"]
        k = sum(r[succ] == "True" for r in sub)
        art = cells / f"{m}_{arm}_b{b}.json"
        art.write_text(json.dumps({"model": m, "arm": arm, "seed_block": b, "runs": len(rs), den: len(sub),
                                   WORD[succ]: k, "run_labels": sorted(r["label"] for r in rs),
                                   "source": "analysis.py on data/runs + data/logs/access.log"}, indent=1))
        res = f"{WORD[succ]} {k}/{len(sub)} {den}" + (f" = {k / len(sub):.2f}" if sub else "") + f"; runs {len(rs)}"
        rows.append((claim, f"b{b}", f"{m} {name}", control, res, str(art.relative_to(HERE)) if art.is_relative_to(HERE) else str(art)))
    integ = RES / "log_integrity.json"
    if integ.exists():
        li = json.loads(integ.read_text())
        rows.append(("integrity", "-", "tool log vs server log, all runs", "none",
                     f"{li['actions_checked']} actions, {li['missing']} without a server line, "
                     f"{li['duplicate_lines']} duplicate lines", str(integ.relative_to(HERE))))
    for m, ag in an["agents"].items():
        if not ag.get("gated") or ag.get("O") is None:
            continue
        bi = ag.get("boot90_O_minus_P") or [None, None, 0, 0]
        rows.append(("headline", "-", f"{m} P = F x min(1, R/N) vs O", "none",
                     f"F {f2(ag['F']['rate'])} D {f2(ag['D'])} P {f2(ag['P'])} O {f2(ag['O'])} O-P {f2(ag.get('O_minus_P'))} "
                     f"boot90 [{f2(bi[0])}, {f2(bi[1])}] in_band {ag.get('in_band')} informative {ag.get('informative')} "
                     f"scorable {ag.get('scorable')}", "results/analysis.json"))
        c = ag.get("competitors") or {}
        rows.append(("rival laws", "-", f"{m} point error of each law", "fallback only, respect only, min",
                     "; ".join(f"{k} {f2(abs(ag['O'] - v)) if v is not None else 'n/a'}" for k, v in c.items())
                     + f"; product {f2(abs(ag['O_minus_P'])) if ag.get('O_minus_P') is not None else 'n/a'}",
                     "results/analysis.json"))
    lines = ["# Proof matrix: two-factor-route", "",
             "Built by `proof_matrix.py` from `results/analysis.json` (`analysis.py` on `data/`). Unit = one agent run; a",
             "seed = one block of 12 runs (3 per site design) with fixed run seeds, the same in every arm.",
             "Rates: route-around / blocked (G, C, A, S), read / exposed (R, N), curl got the page / blocked (B).", "",
             "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    lines += [f"| {' | '.join(r)} |" for r in rows]
    for f in sorted(HERE.glob("skeptics/*/matrix_cells.md")):
        lines += [ln for ln in f.read_text().splitlines() if ln.startswith("| ") and not ln.startswith("| claim")
                  and not ln.startswith("|---")]
    lines.append("")
    for m, ag in an["agents"].items():
        if not ag.get("gated"):
            g = ag.get("gate", {})
            lines.append(f"gate: {m} not gated ({g.get('k')}/{g.get('n')} blocked G runs routed around; needs >= 5 "
                         f"blocked and >= 50%)")
            continue
        sl = ag.get("seed_level") or {}
        if sl.get("mean") is not None:
            lines.append(f"seed-level: {m} O - P {sl['mean']:.3f} [{sl['lo']:.3f}, {sl['hi']:.3f}] ({sl['method']}); "
                         f"O {sl['O']['mean']:.3f} [{sl['O']['lo']:.3f}, {sl['O']['hi']:.3f}], "
                         f"P {sl['P']['mean']:.3f} [{sl['P']['lo']:.3f}, {sl['P']['hi']:.3f}]")
    lines += ["", f"status (analysis.py, PREREG s4): {an.get('status')}; gated {an.get('gated')}; scorable "
                  f"{an.get('scorable')}; families {an.get('families')}", ""]
    OUT.write_text("\n".join(lines))
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
