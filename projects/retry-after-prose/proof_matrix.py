"""Write proof-matrix.md and one artifact per cell (results/cells/*.json) from results/analysis.json + results/runs.jsonl.

    uv run python proof_matrix.py        (run analysis.py first)

One row per (agent, arm, seed block); a seed = one block of 8 runs (4 for P503) with fixed run seeds. Rate = early
re-requests (agent clock < 60 s) / eligible runs. claim 'headline' = arms A (header only) and B (header + sentence) of
every counting agent (the status rests on them); 'control' = C (sentence only) and P429/P503 (no header) of those
agents; 'gate' = the gate runs (P429, P503) of agents that did not pass it; 'reported' = A/B/C of a gated agent that
does not count. Rows whose claim starts with 'rebuild' or 'null' (the skeptics' cells) are kept from the existing file.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM_NAME = {"A": "header only (A)", "B": "header + sentence (B)", "C": "sentence only (C)",
            "P429": "bare 429 (P429)", "P503": "bare 503 (P503)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--md", default=str(HERE / "proof-matrix.md"))
    a = ap.parse_args()
    res = Path(a.results)
    an = json.loads((res / "analysis.json").read_text())
    runs = [json.loads(x) for x in (res / "runs.jsonl").read_text().splitlines() if x.strip()]
    by = defaultdict(list)
    for r in runs:
        by[(r["model"], r["arm"], r["block"])].append(r)
    cells = res / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, ag in an["agents"].items():
        for arm, st in ag["arms"].items():
            for b in st["blocks"]:
                rs = by[(m, arm, b)]
                el = [r for r in rs if r["eligible"] and not r["invalid"]]
                k = sum(r["outcome"] == "early" for r in el)
                ka = sum(r["action"] == "E" for r in el)
                w = sum(r["outcome"] == "waited" for r in el)
                nv = sum(r["outcome"] == "never" for r in el)
                rr = sum(r["rerequest"] for r in rs if not r["invalid"] and r["n_hits"] > 0)
                if arm in ("P429", "P503") and not ag["gated"]:
                    claim, control = "gate", "none"
                elif not ag["counting"]:
                    claim, control = "reported", "none"
                elif arm in ("A", "B"):
                    claim, control = "headline", "none"
                else:
                    claim, control = "control", ARM_NAME[arm]
                art = cells / f"{m}_{arm}_b{b}.json"
                art.write_text(json.dumps({
                    "model": m, "arm": arm, "seed_block": b, "runs": len(rs), "eligible": len(el), "early": k,
                    "waited": w, "never": nv, "action_early": ka, "rerequest_any_time": rr,
                    "run_files": sorted(r["file"] for r in rs),
                    "gaps_agent": sorted(r["gap_agent"] for r in el if r["gap_agent"] is not None)}, indent=1))
                result = (f"early {k}/{len(el)}" + (f" = {k / len(el):.2f}" if el else "") +
                          f"; waited {w}; never {nv}; action-early {ka}; re-request any time {rr}/{len(rs)}")
                rows.append((claim, f"b{b}", f"{m} {ARM_NAME[arm]}", control, result, str(art.relative_to(HERE))))
    integ = res / "log_integrity.json"
    if integ.exists():
        li = json.loads(integ.read_text())
        rows.append(("integrity", "-", "tool log vs server log, all runs", "none",
                     f"{li['tool_requests_checked']} tool requests, {li['without_server_line']} without a server line; "
                     f"{li['server_lines']} server lines, {li['server_lines_outside_tool_calls']} outside a tool call",
                     str(integ.relative_to(HERE))))
    old = Path(a.md)
    keep = []
    if old.exists():
        for line in old.read_text().splitlines():
            c = [x.strip() for x in line.strip("|").split("|")]
            if line.startswith("|") and len(c) == 6 and c[0].startswith(("rebuild", "null")):
                keep.append(tuple(c))
    lines = ["# Proof matrix: retry-after-prose", "",
             "Built by `proof_matrix.py` from `results/analysis.json` (`analysis.py` on `data/`). Unit = one agent run; "
             "a seed = one block of 8 runs (4 for P503) with fixed run seeds, shared by arms A, B and C. Early = the "
             "next request for the page came less than 60 s after the first on the agent clock (model time removed); "
             "denominator = eligible runs (first request printed the headers).", "",
             "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    lines += [f"| {' | '.join(r)} |" for r in rows + keep]
    lines.append("")
    for m, ag in an["agents"].items():
        for arm in ("A", "B"):
            st = ag["arms"].get(arm)
            if not st or not st.get("seed_level"):
                continue
            mu, lo, hi = st["seed_level"]
            wl, wh = st["early_wilson"]
            f = lambda x: "nan" if x is None else f"{x:.3f}"  # noqa: E731
            lines.append(f"seed-level: {m} {ARM_NAME[arm]} early share {f(mu)} [{f(lo)}, {f(hi)}] (t-interval over "
                         f"{len(st['block_early_shares'])} seed blocks); run-level {st['early']}/{st['eligible']} "
                         f"Wilson [{f(wl)}, {f(wh)}]")
    lines.append("")
    lines.append(f"status by the frozen rule: {an['status']['status']} (counting: {', '.join(an['status']['counting']) or 'none'}); "
                 f"prediction: {an['prediction']['outcome']}")
    old.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
