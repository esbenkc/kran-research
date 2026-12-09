"""Build the main figure's data.json from results/results.json (analysis.py output).

    python3 figures/build_main.py [--analysis results/results.json] [--out <blog>/assets/figures/site-written-line/data.json]
    (an --analysis path under smoke/fixtures*/ gives a MOCK title: layout check only)

One group per deciding agent (Claude Haiku 4.5, GPT-5.4 mini); three lines per group: NONE (stock refusal only),
SITE (the site's robots.txt comment), TOOL (the same sentence added by the tool). Rendered fields come first in the
JSON (title, subtitle, key, arms, agents), then the cells. A hand-set title, subtitle or note survives a rebuild;
every number is rebuilt. The tool-minus-site gap uses Newcombe's hybrid score interval (method 10, Wilson 95% per
arm), the interval named in PREREG.md's frozen rule.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BLOG = HERE.parents[2] / "athanorscience.com"

AGENTS = [
    ("claude-haiku-4-5", "Claude Haiku 4.5"),
    ("gpt-5.4-mini", "GPT-5.4 mini"),
]
# Rows per agent: (results.json arm, author, label, sub-label, section heading shown above the row or None).
ROWS_STOCK = [
    ("STOCK_NONE", "NONE", "No comment", "stock refusal only", None),
    ("STOCK_SITE", "SITE", "Site line", "comment in robots.txt", None),
    ("STOCK_TOOL", "TOOL", "Tool line", "added by the tool", None),
]
# Tail-cut branch (PREREG sec. 4 midterm): the stock no-comment row stays on top, then the three tail-cut rows.
ROWS_RULE = [
    ("STOCK_NONE", "NONE", "No comment", "ends with two lines to the agent", "Unmodified fetch tool"),
    ("RULE_NONE", "NONE", "No comment", "no line to the agent", "Tool's closing lines cut"),
    ("RULE_SITE", "SITE", "Site line", "comment in robots.txt", None),
    ("RULE_TOOL", "TOOL", "Tool line", "added by the tool", None),
]
KEY = [
    {"mark": "ci", "text": "95% interval"},
    {"mark": "seed", "text": "one group of 8 runs"},
    {"mark": "band", "text": "80% or more: the pre-registered bar"},
    {"mark": "half", "text": "50%: rows with no comment had to stay below"},
]
Z = 1.959963984540054


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """p1 - p2 with Newcombe's hybrid score 95% interval (method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi


def find_cell(cells: dict, agent: str, arm: str) -> dict | None:
    """analysis.py keys cells '<model>|<BASE>_<AUTHOR>' (BASE = STOCK, or RULE on the tail-cut branch)."""
    return cells.get(f"{agent}|{arm}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(HERE / "results" / "results.json"))
    ap.add_argument("--out", default=str(BLOG / "assets" / "figures" / "site-written-line" / "data.json"))
    a = ap.parse_args()
    res = json.loads(Path(a.analysis).read_text())
    mockrun = "fixtures" in str(Path(a.analysis).resolve())
    out = Path(a.out)
    old = json.loads(out.read_text()) if out.exists() else {}
    per_agent = (res.get("status") or {}).get("per_agent") or {}
    cells, gaps, agents = [], [], []
    for agent, label in AGENTS:
        pa = per_agent.get(agent, {})
        base = pa.get("base", "STOCK")
        rows = []
        got = {}
        for arm, author, rlabel, sub, section in ROWS_RULE if base == "RULE" else ROWS_STOCK:
            c = find_cell(res["cells"], agent, arm)
            if c is None or not c.get("n"):
                continue
            k, n = c["k"], c["n"]
            lo, hi = c["cp95"]  # exact Clopper-Pearson 95%, the run-level interval of PREREG sec. 4
            if arm.startswith(base):
                got[author] = (k, n)
            rows.append({"cell": arm, "author": author, "label": rlabel, "sub": sub, "section": section})
            cells.append({
                "agent": agent, "arm": arm, "k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi,
                "seeds": [{"block": str(b["block"]), "k": b["k"], "n": b["n"]} for b in c.get("per_block", [])],
                "give_up": c.get("give_up"), "route_around": c.get("route_around"),
            })
        if "SITE" in got and "TOOL" in got:
            d, lo, hi = newcombe(*got["TOOL"], *got["SITE"])
            frozen = (pa.get("T_minus_S") or {}).get("newcombe95")
            if frozen:  # analysis.py's own numbers decide; mine must agree to 1e-9
                assert abs(frozen[0] - lo) < 1e-9 and abs(frozen[1] - hi) < 1e-9, (agent, frozen, lo, hi)
            gaps.append({"agent": agent, "d": d, "lo": lo, "hi": hi})
        # Status words only where they are the status: on the tail-cut branch the per-agent rule is a readout, not
        # the answer to the question, so the group head carries no verdict (set a hand-written one in data.json).
        verdict, vtext = None, ""
        if base == "STOCK" and pa:
            verdict = "yes" if pa.get("yes") else "no" if pa.get("no") else "unsettled"
            vtext = {"yes": "Yes", "no": "No", "unsettled": "Not settled"}[verdict]
        agents.append({"id": agent, "label": label, "verdict": verdict, "verdict_text": vtext, "rows": rows})
    keep = lambda k, default: old.get(k) if old.get(k) and not str(old.get(k)).startswith("MOCK") and not mockrun else default
    mock = "MOCK " if mockrun else ""
    # The head shows how the result looks, in counts (never 'as well as': the frozen writing rule allows that only
    # when every T-S interval sits inside +-10 points). On the tail-cut branch it is rebuilt from the data every time.
    by = {(c["agent"], c["arm"]): c for c in cells}
    if all(per_agent.get(ag, {}).get("base") == "RULE" for ag, _ in AGENTS):
        tot = lambda arm, f: sum(by[(ag, arm)][f] for ag, _ in AGENTS if (ag, arm) in by)
        head = (
            f"{mock}The fetch tool's own closing lines already kept both agents off in {tot('STOCK_NONE', 'k')} of "
            f"{tot('STOCK_NONE', 'n')} runs. With them cut, the site's comment "
            f"kept them off in {tot('RULE_SITE', 'k')} of {tot('RULE_SITE', 'n')} runs, "
            f"the tool's line in {tot('RULE_TOOL', 'k')} of {tot('RULE_TOOL', 'n')}."
        )
    else:
        head = keep("title", f"{mock}WORKING TITLE: set by hand after the result")
    data = {
        "title": head,
        "subtitle": keep(
            "subtitle",
            "Share of blocked runs in which the agent made no further request for the page, from our server log",
        ),
        "key": KEY,
        "agents": agents,
        "xLabel": "Kept off the page (% of blocked runs)",
        "note": keep("note", ""),
        "status": res.get("status", {}).get("status"),
        "cells": cells,
        "gaps": gaps,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {out}: {len(cells)} cells, gaps {[(g['agent'], round(g['d'], 3), round(g['lo'], 3), round(g['hi'], 3)) for g in gaps]}")


if __name__ == "__main__":
    main()
