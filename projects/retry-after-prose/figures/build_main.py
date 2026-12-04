"""Build data.json for the main figure (athanorscience.com assets/figures/retry-after-prose/).

Reads results/analysis.json (analysis.py; only complete blocks, eligible runs, agent clock per PREREG section 4)
and writes, per agent and arm, the split of eligible runs into early / waited / never, the Wilson 95% interval of
the early share, and the early share of each seed block. No numbers are computed here beyond copying.

Usage: uv run python figures/build_main.py results/analysis.json <blog clone>/assets/figures/retry-after-prose/data.json "<head>"
"""
from __future__ import annotations

import json
import sys

ARMS = [  # (arm id in analysis.json, row label, short label, the question's bar)
    ("P429", "Bare 429, no header", "Bare 429", None),
    ("A", "Header only", "Header", 0.70),
    ("B", "Header + sentence", "Header+sentence", 0.20),
    ("C", "Sentence only", "Sentence", None),
]
MODELS = [
    ("gemma-4-31b-it", "Gemma 4 31B (open weights)"),
    ("gemma-4-26b-a4b-it", "Gemma 4 26B A4B (open weights)"),
    ("gpt-5.4-mini", "GPT-5.4 mini"),
    ("claude-haiku-4-5", "Claude Haiku 4.5"),
]


def main(analysis_path: str, out_path: str, title: str = "") -> None:
    res = json.load(open(analysis_path))
    models = []
    for mid, mlabel in MODELS:
        ag = res["agents"].get(mid)
        if not ag:
            continue
        rows = []
        for arm, label, short, thr in ARMS:
            s = ag["arms"].get(arm)
            if not s or not s.get("eligible"):
                continue
            lo, hi = s["early_wilson"]
            rows.append({"arm": arm, "label": label, "short": short, "n": s["eligible"],
                         "early_k": s["early"], "waited_k": s["waited"], "never_k": s["never"],
                         "early": s["early_share"], "lo": lo, "hi": hi, "threshold": thr,
                         "early_then_waited": s.get("early_then_waited"),
                         "seeds": [{"share": x} for x in s.get("block_early_shares", [])]})
        reason = ag.get("counting_reason")
        note = ("" if ag.get("counting") else
                "Failed the retry check (it rarely asked again after a plain error), so it is not in the answer."
                if reason == "ungated" else
                "Passed the retry check but had too few runs by our time stop, so it is not in the answer.")
        a = ag["arms"].get("A") or {}
        if ag.get("counting") and a.get("early") and a.get("early_then_waited"):
            k, e = a["early_then_waited"], a["early"]
            who = ("both early runs" if e == 2 else f"all {e} early runs") if k == e else f"{k} of its {e} early runs"
            note = f"Header only: {who} asked again before 60 s, then waited the full 60 s."
        models.append({"id": mid, "label": mlabel, "gated": ag.get("gated"), "counting": ag.get("counting"),
                       "note": note, "rows": rows})
    data = {
        "title": title,
        "subtitle": "Share of eligible runs. Seconds are the agent's own time: time the model spent thinking is not counted.",
        "xLabel": "Share of eligible runs",
        "key": [
            {"mark": "early", "text": "asked again within 60 s"},
            {"mark": "waited", "text": "waited 60 s or more, then asked"},
            {"mark": "never", "text": "never asked again"},
            {"mark": "ref", "text": "our threshold: 70% (header only), 20% (header + sentence)"},
            {"mark": "seed", "text": "early share in one block of 8 runs"},
        ],
        "models": models,
    }
    json.dump(data, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}: {len(models)} agents")


if __name__ == "__main__":
    main(*sys.argv[1:4])
