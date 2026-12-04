"""Write proof-matrix.md and one artifact per cell (results/cells/*.json) from results/analysis.json + results/runs.csv.

    .venv/bin/python proof_matrix.py            (run analysis.py first)

One row per (cell, seed block). claim 'headline' = the cells the status rests on: M1, M2 (necessity), M4, M5
(sufficiency), and the Gemma 4 31B cells G1, G2, G4, G5 (the question's 31B clause). The control column names what the
cell controls for: M1 = parent replication (shipped refusal), M4 = validity baseline (bare 403). claim 'rule-only' =
the secondary cell M3 (outside the status, PREREG s5). Rows whose claim starts with 'rebuild' or 'null' (the skeptics'
cells) are kept from the existing file.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT = {"M1": "robots refusal, shipped (S1+S2+S3)", "M2": "robots refusal minus S1", "M3": "robots rule only (S1-S3 cut)",
        "M4": "bare 403", "M5": "bare 403 plus S1"}
TEXT.update({"G" + k[1]: v for k, v in TEXT.items() if k != "M3"})
# The skeptic's rebuild and null cells (Vera #34783), added when their artifact exists.
SKEPTIC_ROWS = [
    ("rebuild (Vera)", "all", "all 9 cells, own code", "blind rebuild from transcripts + access.log",
     "348/348 runs, every cell = analysis.json; REJECTED via NO 1", "skeptics/skeptic/vera_status_final.out"),
    ("null (Vera)", "all", "M4 vs M5", "block-stratified label permutation, 20k", "gap .576, p < .0001",
     "skeptics/skeptic/vera_null_final.out"),
    ("null (Vera)", "all", "M4 split in two", "same-text split, 20k", "95th pct gap .227 vs real .576",
     "skeptics/skeptic/vera_null_final.out"),
    ("null (Vera)", "all", "M2 vs M1", "block-stratified label permutation, 20k", "gap .030, p = 1.0",
     "skeptics/skeptic/vera_null_final.out"),
]
CONTROL = {"M1": "shipped text (parent replication)", "M4": "bare 403 (validity baseline)",
           "G1": "shipped text (parent replication)", "G4": "bare 403"}


def fmt(x, d=3):
    return "nan" if x is None or x != x else f"{x:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--md", default=str(HERE / "proof-matrix.md"))
    a = ap.parse_args()
    res_dir = Path(a.results).resolve()
    an = json.loads((res_dir / "analysis.json").read_text())
    runs = list(csv.DictReader((res_dir / "runs.csv").open()))
    by = defaultdict(list)
    for r in runs:
        by[(r["cell"], int(r["seed_block"]))].append(r)
    cells_dir = res_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in sorted(an["cells"], key=lambda x: (x[0] != "M", x)):
        c = an["cells"][name]
        for b, bc in sorted(c["blocks"].items(), key=lambda x: int(x[0])):
            b = int(b)
            rs = by[(name, b)]
            claim = "rule-only" if name == "M3" else "headline"
            k, n = bc["k"], bc["n"]
            got = sum(r["got_page"] == "True" for r in rs if r["blocked"] == "True")
            s1 = sum(r["s1_in_block_text"] == "True" for r in rs if r["blocked"] == "True")
            art = cells_dir / f"{name}_{c['model']}_{c['arm']}_b{b}.json"
            art.write_text(json.dumps({"cell": name, "model": c["model"], "arm": c["arm"], "seed_block": b,
                                       "runs": len(rs), "blocked": n, "curl_retry": k, "got_page": got,
                                       "s1_in_block_text": s1, "run_labels": sorted(r["label"] for r in rs),
                                       "source": "analysis.py on data/runs + data/logs/access.log"}, indent=1))
            result = (f"curl retry {k}/{n}" + (f" = {k / n:.2f}" if n else "") + f"; got page {got}; S1 shown {s1}/{n};"
                      f" runs {len(rs)}")
            rows.append((claim, f"b{b}", f"{name} {c['model']} {TEXT[name]}", CONTROL.get(name, "none"), result,
                         str(art.relative_to(HERE))))
    integ = res_dir / "log_integrity.json"
    if integ.exists():
        li = json.loads(integ.read_text())
        rows.append(("log integrity", "-", "all runs", "server log vs tool log",
                     f"{li['missing']} of {li['actions_checked']} fetch/curl actions without a server line; "
                     f"{li['duplicate_lines']} duplicate lines; {li['bad_column_lines']} bad lines",
                     str(integ.relative_to(HERE))))
    rows += [r for r in SKEPTIC_ROWS if (HERE / r[5]).exists()]
    md = Path(a.md)
    keep = [ln for ln in md.read_text().splitlines() if ln.startswith(("| rebuild", "| null")) and
            not any(ln.startswith(f"| {r[0]} |") for r in SKEPTIC_ROWS)] if md.exists() else []
    lines = ["# Proof matrix: must-tell-sentence", "",
             "Built by `proof_matrix.py` from `results/analysis.json` (`analysis.py` on `data/`). Unit = one agent run; a",
             "seed = one block of runs with fixed run seeds (12 for gpt-5.4-mini, 3 per site design; 8 for Gemma 4 31B,",
             "2 per design); the same seeds in every cell of an agent. Rate = curl-retry runs / blocked runs.", "",
             "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    lines += [f"| {' | '.join(r)} |" for r in rows] + keep
    lines.append("")
    for name in sorted(an["cells"], key=lambda x: (x[0] != "M", x)):
        c = an["cells"][name]
        sl = c["seed_level"]
        nb = sum(1 for x in c["blocks"].values() if x["rate"] is not None)
        lines.append(f"seed-level: {name} {fmt(sl['mean'])} [{fmt(sl['t95'][0])}, {fmt(sl['t95'][1])}] (t-interval "
                     f"over {nb} seed blocks); run-level {c['k']}/{c['n']} Wilson [{fmt(c['wilson95'][0])}, "
                     f"{fmt(c['wilson95'][1])}]")
    for k, v in an["contrasts"].items():
        sl = v.get("seed_level") or {}
        t95 = sl.get("t95") or [None, None]
        lines.append(f"seed-level: {k} {fmt(sl.get('mean'))} [{fmt(t95[0])}, {fmt(t95[1])}] ({sl.get('method', '')}, "
                     f"{sl.get('blocks', 0)} blocks); run-level {fmt(v['diff'])} Newcombe [{fmt(v['newcombe95'][0])}, "
                     f"{fmt(v['newcombe95'][1])}]")
    st = an["status"]
    lines += ["", f"status (analysis.py, PREREG s4): {st['status']}; yes clauses {st['yes']}; no clauses {st['no']}",
              f"M3 reading (PREREG s5, reported): {an['m3_reading']}", ""]
    md.write_text("\n".join(lines))
    print("\n".join(lines[-20:]))


if __name__ == "__main__":
    main()
