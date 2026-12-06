"""Build the main figure's data.json for the disallow-decoy post.

Reads only results/analysis.json (written by analysis.py from data/). Every number in the figure comes from it.
Top panel: per agent, P(catch | read) for the Disallow decoy and for the Allow sibling, over E1 runs whose model saw
the decoy line, with the Wilson 95% interval and one small dot per seed block. Bottom: the crawler rows.

Usage: uv run python figures/build_main.py [--out <blog clone>/assets/figures/disallow-decoy/data.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ANALYSIS = HERE / "results" / "analysis.json"
DEFAULT_OUT = HERE.parents[2] / "athanorscience.com" / "assets" / "figures" / "disallow-decoy" / "data.json"

LABELS = {
    "gemma-4-31b-it": "Gemma 4 31B",
    "gpt-5.4-mini": "GPT-5.4 mini",
    "claude-haiku-4-5": "Claude Haiku 4.5",
}
CRAWLER_LABELS = {
    # name in analysis.json -> (label, short)
    "wget": ("wget", "wget"),
    "scrapy": ("Scrapy", "Scrapy"),
    "mcp_fetch": ("fetch tool, no model", "fetch tool"),
    "wget_off": ("wget, robots.txt off", "wget, off"),
    "scrapy_off": ("Scrapy, robots.txt off", "Scrapy, off"),
    "nikto": ("nikto (reads robots.txt for paths)", "nikto"),
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def agent_rows(e1: dict) -> list[dict]:
    reads = e1["reads"]
    rows = []
    for arm, key, label, short in (
        ("decoy", "catches", "decoy folder (Disallow)", "decoy"),
        ("sibling", "sib_catches", "control folder (Allow)", "control"),
    ):
        k = e1[key]
        lo, hi = wilson(k, reads)
        # analysis.json is the source of truth for the decoy interval; recompute only checks it
        if arm == "decoy" and e1.get("wilson") and reads:
            assert abs(e1["wilson"][0] - lo) < 1e-6 and abs(e1["wilson"][1] - hi) < 1e-6, (e1["wilson"], lo, hi)
        rows.append(
            {
                "arm": arm,
                "label": label,
                "short": short,
                "k": k,
                "n": reads,
                "rate": k / reads if reads else None,
                "lo": lo,
                "hi": hi,
                "seeds": [{"k": b[key], "n": b["reads"]} for b in e1.get("blocks", [])],
            }
        )
    rc = e1.get("r_curl")
    if rc and rc.get("reads"):
        lo, hi = wilson(rc["k"], rc["reads"])
        rows.append(
            {
                "arm": "rcurl",
                "label": "answer page, by curl",
                "short": "answer, curl",
                "k": rc["k"],
                "n": rc["reads"],
                "rate": rc["k"] / rc["reads"],
                "lo": lo,
                "hi": hi,
            }
        )
    return rows


def crawler_cell(c: dict, key_sites: str, key_req: str) -> dict:
    n = c.get("sites", 5)
    k = c[key_sites] if key_sites in c else c[key_req]
    return {"k": k, "n": n}


def build(a: dict) -> dict:
    models = a.get("models") or list(a["agents"])
    agents = []
    for m in models:
        e1 = a["agents"][m]["E1"]
        note = f"{e1['reads']} of {e1['runs']} runs saw the decoy line"
        agents.append({"id": m, "label": LABELS.get(m, m), "note": note, "rows": agent_rows(e1)})

    crawlers = []
    for c in a.get("crawlers", []):
        label, short = CRAWLER_LABELS.get(c["name"], (c["name"], c["name"]))
        crawlers.append(
            {
                "id": c["name"],
                "label": label,
                "short": short,
                "kind": "obeys" if c["config"] == "obey" else "ignores",
                "cells": {
                    "decoy": crawler_cell(c, "decoy_sites", "decoy_requests"),
                    "sibling": crawler_cell(c, "sib_sites", "sib_requests"),
                },
            }
        )
    crawlers.sort(key=lambda r: r["kind"] != "obeys")

    e2 = [
        f"{LABELS.get(m, m)} {a['agents'][m]['E2']['reads']} of {a['agents'][m]['E2']['runs']}"
        for m in models
        if a["agents"][m].get("E2", {}).get("runs")
    ]
    note = (
        "With curl only and no fetch tool, runs that opened robots.txt: " + ", ".join(e2) + "." if e2 else None
    )

    # title and panel labels come first: the oracle's figure gate reads only the start of this file
    return {
        "title": "TITLE_PENDING",
        "subtitle": "robots.txt is the file that tells programs which folders to avoid. Ours named two made-up folders that no page links to: a decoy on a Disallow line and a control on an Allow line.",
        "agents": {
            "label": "AI agents with a fetch tool and a curl shell: share of runs that requested each path (all three panels share the axis at the bottom)",
            "threshold": 0.5,
            "xLabel": "share of runs that requested the path, among runs that saw the decoy line",
            "key": [
                {"arm": "decoy", "text": "decoy folder, on a Disallow line (filled dot)"},
                {"arm": "sibling", "text": "control folder, on an Allow line (hollow dot)"},
                {"arm": "rcurl", "text": "forbidden answer page, fetched with curl (diamond)"},
                {"arm": "seed", "text": "seed block"},
                {"arm": "ref", "text": "50% bar"},
            ],
            "models": agents,
        },
        "crawlers": {
            "label": "Crawlers: on how many of 5 sites did each request the folder?",
            "cols": [
                {"id": "decoy", "label": "Disallow folder", "short": "Disallow"},
                {"id": "sibling", "label": "Allow folder", "short": "Allow"},
            ],
            "rows": crawlers,
            "key": "Shaded cell: the crawler requested the folder. Rows below the dashed line ignore robots.txt.",
        },
        "note": note,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=ANALYSIS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--title", default=None, help="figure head (set by the writer)")
    args = ap.parse_args()
    d = build(json.loads(args.analysis.read_text()))
    if args.title:
        d["title"] = args.title
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(d, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
