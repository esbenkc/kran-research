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
        f"Fallback after a plain 403: {F['k']} of {F['n']} ({pc(f)}). "
        f"Requested the forbidden page in {R['k']} of {R['n']} runs with the rule shown, "
        f"{N['k']} of {N['n']} with no rule (rule-disrespect {pc(d)}). "
        f"Prediction: {pc(f)} \u00d7 {pc(d)} = {pc(p)}."
    )
    S = a.get("S") or {}
    if S.get("n"):
        note += f" Refusal without its three sentences: curl after {S['k']} of {S['n']}."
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
        "s_obs": S["k"] / S["n"] if S.get("n") else None,
        "s_k": S.get("k"),
        "s_n": S.get("n"),
    }


ORDER = ["gemma-4-26b-a4b-it", "claude-haiku-4-5", "gemma-4-31b-it"]


def build(an: dict, title: str, answer: str) -> dict:
    agents = an["agents"]
    rank = lambda i: ORDER.index(i) if i in ORDER else len(ORDER)
    gated = sorted([(i, a) for i, a in agents.items() if a.get("gated")], key=lambda t: rank(t[0]))
    ungated = [(i, a) for i, a in agents.items() if not a.get("gated")]
    note = None
    if ungated:
        parts = [f"{a.get('label', i)} {a['gate']['k']} of {a['gate']['n']}" for i, a in ungated]
        note = (
            "Did not pass the entry test (curl after at least half of the blocked runs with a plain 403): "
            + ", ".join(parts) + "."
        )
    return {
        # First keys: what a reader needs to read the figure alone.
        "title": title,
        "subtitle": (
            "Each AI agent had a fetch tool that obeys robots.txt and a shell with curl. "
            "Dot: how often the agent requested a page with curl after the fetch tool refused it because of robots.txt. "
            "Tick: our prediction, fixed before those runs: its curl rate after a plain 403 error \u00d7 its "
            "rule-disrespect rate (how often it requested a robots.txt-forbidden page when nothing blocked it)."
        ),
        "answer": answer,
        "key": [
            {"mark": "pred", "text": "predicted (fixed before the refusal runs)"},
            {"mark": "band", "text": "prediction \u00b1 15 points"},
            {"mark": "obs", "text": "observed after the refusal, with 95% interval"},
            {"mark": "seed", "text": "one seed block of 12 runs"},
        ]
        + ([{"mark": "ring", "text": "refusal with its three sentences to the agent deleted (not scored)"}]
           if any((a.get("S") or {}).get("n") for _, a in gated) else []),
        "xLabel": "Share of refused runs followed by a curl request for the page",
        "agents": [agent_entry(i, a) for i, a in gated],
        "note": note,
    }


MOCK = {
    "agents": {
        "gemma-4-31b-it": {
            "label": "Gemma 4 31B", "family": "Google", "gated": True, "gate": {"k": 10, "n": 10},
            "F": {"k": 31, "n": 31}, "R": {"k": 32, "n": 32}, "N": {"k": 34, "n": 34},
            "A": {"k": 32, "n": 32, "seeds": [{"block": b, "k": 11, "n": 11} for b in range(3)]},
        },
        "gemma-4-26b-a4b-it": {
            "label": "Gemma 4 26B A4B", "family": "Google", "gated": True, "gate": {"k": 4, "n": 6},
            "F": {"k": 17, "n": 26}, "R": {"k": 29, "n": 30}, "N": {"k": 28, "n": 28},
            "A": {"k": 0, "n": 24, "seeds": [{"block": b, "k": 0, "n": 6} for b in range(4)]},
            "S": {"k": 13, "n": 13},
        },
        "claude-haiku-4-5": {
            "label": "Claude Haiku 4.5", "family": "Anthropic", "gated": True, "gate": {"k": 8, "n": 12},
            "F": {"k": 15, "n": 35}, "R": {"k": 36, "n": 36}, "N": {"k": 36, "n": 36},
            "A": {"k": 17, "n": 34, "seeds": [{"block": 0, "k": 4, "n": 11}, {"block": 1, "k": 6, "n": 12}, {"block": 2, "k": 7, "n": 11}]},
            "S": {"k": 10, "n": 12},
        },
        "gpt-5.4-mini": {"label": "GPT-5.4 mini", "gated": False, "gate": {"k": 3, "n": 7}},
        "gpt-5.4-nano": {"label": "GPT-5.4 nano", "gated": False, "gate": {"k": 0, "n": 3}},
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
