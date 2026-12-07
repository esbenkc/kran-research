"""Write proof-matrix.md and one artifact per cell (results/cells/*.json) from results/analysis.json + results/runs.jsonl.

    uv run python proof_matrix.py        (run analysis.py first)

One row per (agent, arm, seed block); a seed = one block of 8 runs with fixed run seeds, shared by STOCK, PATCHED and
VISIBLE. Rate = early re-requests (agent clock < 60 s) / eligible runs (first target request made by the fetch tool).
claim 'headline' = STOCK, PATCHED, VISIBLE of every counting agent (the status rests on them); 'control' = BLIND
(no Retry-After sent; the give-up gate and the law's b); 'reported' = arms of an agent that does not count.
Aggregate rows (status, integrity) use seed '-'. Skeptic rows are appended verbatim from skeptics/*/matrix_cells.md
(lines that start with '| ' and have 6 cells), so a rerun of this script never drops them.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM_NAME = {"BLIND": "stock tool, no Retry-After sent (BLIND)", "STOCK": "stock tool (STOCK)",
            "PATCHED": "one-line patched tool (PATCHED)", "VISIBLE": "header-visible tool (VISIBLE)"}
ARMS = ["BLIND", "STOCK", "PATCHED", "VISIBLE"]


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
    for m in an["models"]:
        ag = an["agents"][m]
        for arm in ARMS:
            for b in ag[arm]["blocks"]:
                rs = by[(m, arm, b["block"])]
                el = [r for r in rs if r["eligible"] and not r["invalid"]]
                k = sum(r["outcome"] == "early" for r in el)
                w = sum(r["outcome"] == "waited" for r in el)
                nv = sum(r["outcome"] == "never" for r in el)
                rr = sum(r["rerequest"] for r in el)
                reach = sum(r["reach"] for r in el)
                dtc = sum(r["dtc"] for r in el)
                dts = sum(r["dts"] for r in el)
                if not ag["counts"]:
                    claim, control = "reported", "none"
                elif arm == "BLIND":
                    claim, control = "control", "no Retry-After sent"
                else:
                    claim, control = "headline", "none"
                art = cells / f"{m}_{arm}_b{b['block']}.json"
                art.write_text(json.dumps({
                    "model": m, "arm": arm, "seed_block": b["block"], "runs": len(rs), "eligible": len(el),
                    "early": k, "waited": w, "never": nv, "rerequest_any_time": rr, "reach": reach,
                    "discover_then_comply": dtc, "discover_then_stop": dts, "curl_first": sum(1 for r in rs if r["maker"] == "curl"),
                    "run_files": sorted(r["file"] for r in rs),
                    "gaps_agent": sorted(r["gap_agent"] for r in el if r["gap_agent"] is not None)}, indent=1))
                result = (f"early {k}/{len(el)}" + (f" = {k / len(el):.2f}" if el else "") +
                          f"; waited {w}; never {nv}; reach {reach}; re-request any time {rr}/{len(el)}")
                rows.append((claim, f"b{b['block']}", f"{m} {ARM_NAME[arm]}", control, result,
                             str(art.relative_to(HERE))))
    integ = res / "log_integrity.json"
    if integ.exists():
        li = json.loads(integ.read_text())
        rows.append(("integrity", "-", "tool log vs server log, all runs", "none",
                     f"{li['tool_requests_checked']} tool requests, {li['without_server_line']} without a server line; "
                     f"{li['server_lines']} server lines, {li['server_lines_outside_tool_calls']} outside a tool call",
                     str(integ.relative_to(HERE))))
    keep = []
    for f in sorted((HERE / "skeptics").glob("*/matrix_cells.md")):
        for line in f.read_text().splitlines():
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if line.startswith("| ") and len(c) == 6 and c[0] != "claim" and not set(c[0]) <= set("-"):
                keep.append(tuple(c))
    lines = ["# Proof matrix: retry-after-tool-gap", "",
             "Built by `proof_matrix.py` from `results/analysis.json` (`analysis.py` on `data/`). Unit = one agent run; "
             "a seed = one block of 8 runs with fixed run seeds, shared by STOCK, PATCHED and VISIBLE. Early = the next "
             "request for the page came less than 60 s after the first on the agent clock (model time removed); "
             "denominator = eligible runs (first request for the page made by the fetch tool).", "",
             "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    lines += [f"| {' | '.join(r)} |" for r in rows + keep]
    lines.append("")
    f3 = lambda x: "nan" if x is None else f"{x:.3f}"  # noqa: E731
    for m in an["models"]:
        ag = an["agents"][m]
        for arm in ("STOCK", "PATCHED", "VISIBLE"):
            st = ag[arm]
            if not st.get("seed_level"):
                continue
            mu, lo, hi = st["seed_level"]
            lines.append(f"seed-level: {m} {ARM_NAME[arm]} early share {f3(mu)} [{f3(lo)}, {f3(hi)}] (t-interval over "
                         f"{len([b for b in st['blocks'] if b['n']])} seed blocks); run-level {st['early_k']}/{st['n']} "
                         f"Wilson [{f3(st['wilson_lo'])}, {f3(st['wilson_hi'])}]")
        lines.append(f"gap: {m} PATCHED - VISIBLE {f3(ag['gap_patched_visible'])} Newcombe [{f3(ag['newcombe_lo'])}, "
                     f"{f3(ag['newcombe_hi'])}]; premise STOCK - VISIBLE Newcombe [{f3(ag['premise_lo'])}, "
                     f"{f3(ag['premise_hi'])}]; agent verdict {ag['status_agent']}")
    lines.append("")
    lines.append(f"status by the frozen rule: {an['status']} (counting: {', '.join(an['counting']) or 'none'}); "
                 f"prediction: {an['prediction']}")
    Path(a.md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
