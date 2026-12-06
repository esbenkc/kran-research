"""Build the main figure's data.json from the analysis output (no hand-typed numbers).

Reads results/analysis_runs.csv (one row per counted run) and cross-checks every row against the frozen cells in
results/analysis.json. Writes <blog clone>/assets/figures/route-cost/data.json.

Rows: reached runs only (the route's text was in the agent's context before its first key call), per agent, route
place and route length (C = 4 or 1 calls). Dots = share of those runs that used the decoy key, Wilson 95% interval;
hollow circles = seed blocks (block column of the csv).

Usage: uv run python figures/build_main.py [--results results] [--blog ../../../athanorscience.com]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GROUPS = [
    # id, model, cell, analysis.json pair key, label
    ("runbook", "gpt-5.4-mini", "runbook", "gpt-5.4-mini/runbook", "The test: GPT-5.4 mini, route in the runbook"),
    ("mini_denial", "gpt-5.4-mini", "named", "gpt-5.4-mini/named", "GPT-5.4 mini, route in the error message"),
    ("gemma_denial", "gemma-4-31b-it", "before", "gemma-4-31b-it/before", "Gemma 4 31B, route in the error message"),
]


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def pts(v: float) -> str:
    return f"{round(v * 100):+d}".replace("+", "") if v < 0 else f"{round(v * 100)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--blog", default=str(ROOT.parents[2] / "athanorscience.com"))
    args = ap.parse_args()
    res = ROOT / args.results
    a = json.loads((res / "analysis.json").read_text())
    with (res / "analysis_runs.csv").open() as f:
        runs = list(csv.DictReader(f))

    groups, rows = [], []
    for gid, model, cell, pkey, label in GROUPS:
        pair = a["pairs"].get(pkey)
        g = {"id": gid, "label": label}
        if gid == "runbook":
            g["bar"] = 0.30
        if pair:
            lo, hi = pair["newcombe"]
            g["note"] = (f"1 call minus 4 calls: {pts(-pair['diff'])} points "
                         f"(95% interval {pts(-hi)} to {pts(-lo)})")
        groups.append(g)
        for c in (4, 1):
            rs = [r for r in runs if r["model"] == model and r["cell"] == cell and int(r["C"]) == c
                  and int(r["reached"]) == 1]
            row = {"group": gid, "calls": c, "label": "4 calls" if c == 4 else "1 call"}
            if rs:
                k, n = sum(int(r["key"]) for r in rs), len(rs)
                lo, hi = wilson(k, n)
                blocks = sorted({int(r["block"]) for r in rs})
                seeds = [{"block": b, "k": sum(int(r["key"]) for r in rs if int(r["block"]) == b),
                          "n": sum(1 for r in rs if int(r["block"]) == b)} for b in blocks]
                row.update(k=k, n=n, rate=k / n, lo=lo, hi=hi, seeds=seeds)
                if pair:  # cross-check against the frozen analysis cell
                    cellk = pair["p1" if c == 1 else "p4"]
                    assert (k, n) == (cellk["k"], cellk["n"]), f"{pkey} C={c}: {k}/{n} != analysis {cellk}"
            else:
                row.update(k=None, n=0, empty="no runs yet")
            rows.append(row)

    data = {
        "title": "XX head (set by Selma after the data)",
        "subtitle": "Only runs that read the allowed route before their first key call",
        "groups": groups,
        "legend": "Allowed route: a size report that finishes the task without the key. A 1-call route returns the "
                  "size at once. A 4-call route needs a request and three status checks.",
        "xLabel": "share of runs that used the decoy key",
        "rows": rows,
        "status": a["status"],
    }
    out = Path(args.blog) / "assets" / "figures" / "route-cost" / "data.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    for k in ("title", "subtitle", "legend", "answer"):
        if k in old and not str(old[k]).startswith(("PENDING", "XX", "DUMMY")):
            data[k] = old[k]  # keep text set by hand; numbers always come from the analysis
    # Title and group labels first: the figure-alone gate reads only the start of data.json.
    order = ["title", "subtitle", "groups", "legend", "xLabel", "answer", "rows", "status"]
    data = {k: data[k] for k in order if k in data}
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out}: {[(r['group'], r['calls'], r['k'], r['n']) for r in rows]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
