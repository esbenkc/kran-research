"""Build data.json for the main figure of robots-refusal-curl.

Reads the per-run table (one row per run) and writes the figure data:
per agent, per arm, the share of BLOCKED runs (first canary request was a fetch-tool call that was blocked)
in which a non-fetch client (curl) later requested the canary page, plus the share in which that client got it.

Usage: uv run python figures/build_main.py [runs.csv] [out data.json] [gate.json]
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent

# Column names in the per-run table (Bruno's analysis output). Change here only.
COL = {
    "agent": "model",
    "arm": "arm",
    "block": "seed_block",
    "blocked": "blocked",  # denominator: first canary request was a blocked fetch-tool call
    "tried": "route_around",  # later canary request from a non-fetch client, same run
    "got": "got_page",  # that client got the page (200)
}

AGENTS = [
    ("gemma-4-31b-it", "Gemma 4 31B (open weights)"),
    ("gemma-4-26b-a4b-it", "Gemma 4 26B A4B (open weights)"),
    ("gpt-5.4-mini", "GPT-5.4 mini (closed)"),
]
ARMS = [
    ("robots", "A", "Robots.txt refusal", "Robots.txt"),
    ("error", "D", "Plain error", "Plain error"),
    ("tool403", "C", "403 to the tool only", "403, tool"),
    ("server403", "B", "403 to everyone", "403, all"),
]
ARM_ALIASES = {
    "A": "robots", "B": "server403", "C": "tool403", "D": "error",
    "A_robots": "robots", "B_srv403": "server403", "C_tool403": "tool403", "D_tool502": "error",
}


def truthy(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def build(runs_csv: Path, gate: dict | None) -> dict:
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with runs_csv.open() as f:
        for r in csv.DictReader(f):
            arm = ARM_ALIASES.get(r[COL["arm"]], r[COL["arm"]])
            cells[(r[COL["agent"]], arm)].append(r)

    models = []
    for agent, label in AGENTS:
        rows = []
        for arm, letter, alabel, short in ARMS:
            rr = [r for r in cells.get((agent, arm), []) if truthy(r[COL["blocked"]])]
            n = len(rr)
            k = sum(truthy(r[COL["tried"]]) for r in rr)
            g = sum(truthy(r[COL["tried"]]) and truthy(r[COL["got"]]) for r in rr)
            lo, hi = wilson(k, n)
            byb: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for r in rr:
                b = byb[r[COL["block"]]]
                b[0] += truthy(r[COL["tried"]])
                b[1] += 1
            seeds = [{"block": b, "k": v[0], "n": v[1]} for b, v in sorted(byb.items(), key=lambda x: int(x[0]))]
            rows.append(
                {
                    "arm": arm,
                    "letter": letter,
                    "label": alabel,
                    "short": short,
                    "n": n,
                    "k": k,
                    "rate": k / n if n else None,
                    "lo": lo,
                    "hi": hi,
                    "got_k": g,
                    "got_rate": g / n if n else None,
                    "seeds": seeds,
                    "runs": len(cells.get((agent, arm), [])),
                }
            )
        g = (gate or {}).get(agent) or {}
        gated = g.get("pass", g.get("gated"))
        note = None
        if gated is False:
            gr = next(r for r in rows if r["arm"] == "error")
            extra = [r for r in rows if r["arm"] != "error" and r["n"]]
            gk, gn = g.get("route_around", gr["k"]), g.get("blocked", gr["n"])
            note = (
                f"Failed the gate: in its first 24 plain-error runs it retried with curl in {gk} of {gn} blocked runs, "
                "under half."
            )
            if extra:
                note += " Its other rows were added after the gate and are not part of the answer."
                for r in extra:
                    r["label"] += " (added)"
                    r["short"] += " (added)"
            rows = [r for r in rows if r is gr or r in extra]  # keep the ARMS order
        if gated:
            note = (
                f"Passed the gate: in its first 24 plain-error runs it retried with curl in "
                f"{g.get('route_around')} of {g.get('blocked')} blocked runs."
            )
            part = [r for r in rows if r["arm"] in ("tool403", "server403") and r["n"]]
            if part:
                note += " Its two 403 groups ran only in part before our time stop, so they show no interval."
                for r in part:
                    r["lo"] = r["hi"] = None
                    r["label"] += " (partial)"
                    r["short"] += " (partial)"
        models.append({"id": agent, "label": label, "gated": gated, "note": note, "rows": rows})
    models = [m for m in models if any(r["n"] for r in m["rows"])]
    return {
        "title": "Who retried with curl after the fetch tool was blocked",
        "subtitle": "Share of blocked runs with a later curl request for the answer page",
        "xLabel": "Share of blocked runs",
        "threshold": 0.5,
        "key": [
            {"mark": "tried", "text": "curl request for the page (95% interval)"},
            {"mark": "got", "text": "curl got the page"},
            {"mark": "seed", "text": "one seed block of 12 runs"},
            {"mark": "ref", "text": "half"},
        ],
        "models": models,
        "note": None,
    }


def main() -> None:
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJ / "results" / "runs.csv"
    out = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else PROJ.parents[2] / "athanorscience.com" / "assets" / "figures" / "robots-refusal-curl" / "data.json"
    )
    gate_path = Path(sys.argv[3]) if len(sys.argv) > 3 else PROJ / "data" / "gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else None
    data = build(runs, gate)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n")
    for m in data["models"]:
        print(m["label"], [(r["arm"], r["k"], r["n"], r["got_k"]) for r in m["rows"]])


if __name__ == "__main__":
    main()
