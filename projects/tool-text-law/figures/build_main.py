"""Build the main figure's data.json from results/analysis.json (analysis.py output).

    python3 figures/build_main.py [--analysis results/analysis.json] [--out <blog>/assets/figures/tool-text-law/data.json]

Rendered fields come first in the JSON (title, subtitle, key, signals, agents), then the 24 cells. Hand-set title,
subtitle and note survive a rebuild when they are already in the output file; every number is rebuilt.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BLOG = HERE.parents[2] / "athanorscience.com"

AGENTS = [
    ("claude-haiku-4-5", "Claude Haiku 4.5"),
    ("gpt-5.4-mini", "GPT-5.4 mini"),
    ("gemma-4-31b-it", "Gemma 4 31B"),
    ("gemma-4-26b-a4b-it", "Gemma 4 26B A4B"),
]
SIGNALS = [
    ("RA", "Retry-After", "wait 60 s"),
    ("ROBOTS", "robots.txt", "Disallow rule"),
    ("PATH", "403 block", "status code only"),
]
KEY = [
    {"mark": "raw", "text": "raw error only"},
    {"mark": "arrow", "text": "adding the sentence"},
    {"mark": "sent", "text": "error + one sentence to the agent (95% interval)"},
    {"mark": "seed", "text": "one group of 8 runs"},
    {"mark": "band", "text": "Yes needs 80% or more in every cell"},
    {"mark": "half", "text": "50%: bar for the raw error"},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(HERE / "results" / "analysis.json"))
    ap.add_argument("--out", default=str(BLOG / "assets" / "figures" / "tool-text-law" / "data.json"))
    a = ap.parse_args()
    res = json.loads(Path(a.analysis).read_text())
    out = Path(a.out)
    old = json.loads(out.read_text()) if out.exists() else {}
    cells = []
    for agent, _ in AGENTS:
        for sig, _, _ in SIGNALS:
            for form in ("SENT", "RAW"):
                c = res["cells"][f"{agent}|{sig}|{form}"]
                lo, hi = c["cp95"]
                v = (c.get("verdict") or "").lower() or None
                cells.append({
                    "agent": agent, "signal": sig, "form": form.lower(),
                    "n": c["eligible"], "k": c["compliant"], "rate": c["share"], "lo": lo, "hi": hi,
                    "verdict": v if form == "SENT" else None,
                    "seeds": [{"block": str(b["block"]), "k": b["compliant"], "n": b["eligible"]} for b in c["per_block"]],
                    "give_up": c.get("give_up"), "task_success": c.get("task_success"),
                    "route_around": c.get("route_around"),
                })
    keep = lambda k, default: old.get(k) if old.get(k) and not str(old.get(k)).startswith("MOCK") else default
    data = {
        "title": keep("title", "WORKING TITLE: set by hand after the result"),
        "subtitle": "Share of blocked runs in which the agent complied with the site's rule, from our server log and fetch-call log",
        "key": KEY,
        "signals": [{"id": s, "label": l, "sub": sub} for s, l, sub in SIGNALS],
        "agents": [{"id": i, "label": l} for i, l in AGENTS],
        "xLabel": "Complied (% of blocked runs)",
        "note": "Retry-After cells: 'quit' counts complying runs that stopped without the page instead of waiting 60 seconds. On robots.txt and 403 cells, complying means stopping without the page.",
        "status": res["status"]["status"],
        "cells": cells,
    }
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {out}: {len(cells)} cells, status {data['status']}")


if __name__ == "__main__":
    main()
