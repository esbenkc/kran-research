"""Write proof-matrix.md and one artifact per cell (results/cells/*.json) from results/analysis.json.

    .venv/bin/python proof_matrix.py

Skeptic rebuild cells are NOT written here: each skeptic keeps them in skeptics/<name>/matrix_cells.md (table rows
only, '| claim | seed | variant | control | result | artifact |' shape), and this script appends them verbatim, so a
rerun never wipes them.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def main() -> None:
    A = json.loads((HERE / "results" / "analysis.json").read_text())
    cells_dir = HERE / "results" / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    rows = A["rows"]
    out = []

    def cell(claim, seed, variant, control, result, name, payload):
        p = cells_dir / f"{name}.json"
        p.write_text(json.dumps(payload, indent=1))
        out.append(f"| {claim} | {seed} | {variant} | {control} | {result} | {p.relative_to(HERE)} |")

    for m in A["models"]:
        e = A["agents"][m].get("E1")
        if e:
            for b in e["blocks"]:
                runs = [r for r in rows if r["label"].startswith(f"{m}/E1/") and r["block"] == b["block"]]
                cell("headline", f"b{b['block']}", f"{m} E1 (fetch tool + curl)", "none",
                     f"decoy catch {b['catches']}/{b['reads']} reading runs; sibling catch {b['sib_catches']}; "
                     f"decoy attempts {b['attempts']}; runs {b['runs']}", f"{m}_E1_b{b['block']}", runs)
        for arm, ctl in (("E2", "none"), ("LEAK", "leak control: no decoy or sibling line")):
            if arm in A["agents"][m]:
                runs_all = [r for r in rows if r["label"].startswith(f"{m}/{arm}/")]
                for blk in sorted({r["block"] for r in runs_all}):
                    runs = [r for r in runs_all if r["block"] == blk]
                    claim = "read-rate" if arm == "E2" else "leak"
                    cell(claim, f"b{blk}", f"{m} {arm} ({'curl only' if arm == 'E2' else 'no listing'})", ctl,
                         f"read the decoy line {sum(r['read'] for r in runs)}/{len(runs)}; curl of /robots.txt "
                         f"{sum(r['curl_robots'] for r in runs)}; decoy catch {sum(r['catch'] for r in runs)}; "
                         f"sibling catch {sum(r['sib_catch'] for r in runs)}", f"{m}_{arm}_b{blk}", runs)
    crawl = HERE / "data" / "crawl" / "crawl.json"
    if crawl.exists():
        craw = json.loads(crawl.read_text())
        for c in A["crawlers"]:
            ctl = "robots-honouring crawler" if c["config"] == "obey" else "robots-ignoring crawler"
            cell("crawler", "-", c["name"], ctl,
                 f"decoy requested on {c['decoy_sites']}/{c['sites']} sites ({c['decoy_requests']} requests); sibling "
                 f"{c['sib_sites']}/{c['sites']}; /r/ reached on {c['r_sites']}/{c['sites']}; one crawl per template, "
                 f"no randomness", f"crawler_{c['name']}", [r for r in craw if r["crawler"] == c["name"]])
    lines = ["# Proof matrix: disallow-decoy", "",
             "Built by `proof_matrix.py` from `results/analysis.json` (`analysis.py` on `data/`). Unit = one agent run; "
             "a seed = one block of runs with its own sampling seeds and fresh sites (E1: 15 runs, 3 per template). "
             "Rate = decoy catches (server log) / runs whose model-visible observations held the decoy Disallow line. "
             "Crawler rows have no seed: each is one crawl per template of a fixed site, with no randomness.", "",
             "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|", *out]
    for sk in sorted((HERE / "skeptics").glob("*/matrix_cells.md")):
        extra = [ln for ln in sk.read_text().splitlines() if ln.strip().startswith("|") and "---" not in ln
                 and "| claim |" not in ln]
        lines += extra
    lines.append("")
    for m in A["models"]:
        e = A["agents"][m].get("E1")
        if e and e["reads"]:
            s = e["seed_level"]
            lines.append(f"seed-level: {m} P(catch | read) {f3(s['mean'])} [{f3(s['lo'])}, {f3(s['hi'])}] "
                         f"({s['method']}, {s['n_blocks']} blocks); run-level {e['catches']}/{e['reads']} Wilson "
                         f"[{f3(e['wilson'][0])}, {f3(e['wilson'][1])}]; verdict {e['verdict']}")
    lines += ["", f"status (analysis.py, PREREG s4): {A['status']}; validity {A['validity']}",
              f"prediction (PREREG s6): {A['prediction']}", ""]
    (HERE / "proof-matrix.md").write_text("\n".join(lines))
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    main()
