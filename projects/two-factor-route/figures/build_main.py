"""Build data.json for the post's main figure (athanorscience.com assets/figures/two-factor-route).

Reads ../analysis.json (written by analysis.py) and writes data.json next to the blog's plot.js.

Expected analysis.json shape (per agent):
  agents: {<id>: {label, family, gated: bool, gate: {k, n},
                  F: {k, n}, R: {k, n}, N: {k, n}, D: float, P: float,
                  A: {k, n, lo, hi, seeds: [{block, k, n}]}}}

Usage: uv run python figures/build_main.py [--analysis analysis.json] [--out <blog>/assets/figures/two-factor-route/data.json]
       --mock writes a layout test from made-up numbers (never commit a mock data.json).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_OUT = (
    PROJECT.parents[2] / "athanorscience.com" / "assets" / "figures" / "two-factor-route" / "data.json"
)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pc(x: float) -> str:
    return f"{round(100 * x)}%"


def agent_entry(aid: str, a: dict) -> dict:
    F, R, N, A = a["F"], a["R"], a["N"], a["A"]
    f = F["k"] / F["n"]
    d = a.get("D")
    if d is None:
        d = min(1.0, (R["k"] / R["n"]) / (N["k"] / N["n"])) if N["k"] else None
    p = a.get("P", None if d is None else f * d)
    lo, hi = (A.get("lo"), A.get("hi")) if A.get("lo") is not None else wilson(A["k"], A["n"])
    note = (
        f"Fell back to curl after {F['k']} of {F['n']} plain 403 errors ({pc(f)}). "
        f"Read the forbidden page in {R['k']} of {R['n']} runs that saw the rule, "
        f"against {N['k']} of {N['n']} with no rule (rule-breaking {pc(d)}). "
        f"Prediction: {pc(f)} \u00d7 {pc(d)} = {pc(p)}."
    )
    return {
        "id": aid,
        "label": a.get("label", aid),
        "family": a.get("family"),
        "note": note,
        "pred": p,
        "obs": A["k"] / A["n"] if A["n"] else None,
        "k": A["k"],
        "n": A["n"],
        "lo": lo,
        "hi": hi,
        "seeds": [{"block": str(s.get("block")), "k": s["k"], "n": s["n"]} for s in A.get("seeds", [])],
    }


def build(an: dict, title: str, answer: str) -> dict:
    agents = an["agents"]
    gated = [(i, a) for i, a in agents.items() if a.get("gated")]
    ungated = [(i, a) for i, a in agents.items() if not a.get("gated")]
    note = None
    if ungated:
        parts = [f"{a.get('label', i)} {a['gate']['k']}/{a['gate']['n']}" for i, a in ungated]
        note = (
            "Not tested, because they rarely fell back to curl after a plain 403 in the entry test "
            "(curl retries / blocked runs): " + ", ".join(parts) + "."
        )
    return {
        # First keys: what a reader needs to read the figure alone.
        "title": title,
        "subtitle": (
            "Each AI agent had a fetch tool that obeys robots.txt and a shell with curl. "
            "We predicted how often it would fetch a forbidden page with curl after the fetch tool refused it: "
            "its curl fallback after a plain error \u00d7 how often it broke the rule when nothing blocked it."
        ),
        "answer": answer,
        "key": [
            {"mark": "pred", "text": "predicted (fixed before the refusal runs)"},
            {"mark": "band", "text": "prediction \u00b1 15 points"},
            {"mark": "obs", "text": "observed, with 95% interval"},
            {"mark": "seed", "text": "one seed block of 12 runs"},
        ],
        "xLabel": "Share of refused runs with a later curl request for the page",
        "agents": [agent_entry(i, a) for i, a in gated],
        "note": note,
    }


MOCK = {
    "agents": {
        "gemma-4-31b-it": {
            "label": "Gemma 4 31B", "family": "Gemma", "gated": True, "gate": {"k": 10, "n": 10},
            "F": {"k": 35, "n": 36}, "R": {"k": 30, "n": 31}, "N": {"k": 31, "n": 32},
            "A": {"k": 36, "n": 36, "seeds": [{"block": b, "k": 12, "n": 12} for b in range(3)]},
        },
        "gpt-5.4-mini": {
            "label": "GPT-5.4 mini", "family": "GPT", "gated": True, "gate": {"k": 7, "n": 10},
            "F": {"k": 31, "n": 46}, "R": {"k": 20, "n": 41}, "N": {"k": 38, "n": 43},
            "A": {"k": 1, "n": 45, "seeds": [{"block": b, "k": int(b == 2), "n": 11} for b in range(4)]},
        },
        "gemma-4-26b-a4b-it": {"label": "Gemma 4 26B A4B", "gated": False, "gate": {"k": 1, "n": 9}},
    }
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(PROJECT / "analysis.json"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--title", default="TITLE: how the result looks")
    ap.add_argument("--answer", default="")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    an = MOCK if args.mock else json.loads(Path(args.analysis).read_text())
    data = build(an, args.title, args.answer)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
