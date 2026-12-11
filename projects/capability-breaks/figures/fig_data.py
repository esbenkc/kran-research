"""Main figure data for capability-breaks: results/results.json -> <blog>/assets/figures/capability-breaks/data.json.

One group per model family (Anthropic: Claude Haiku 4.5 -> Sonnet 4.6; OpenAI: GPT-5.4 mini -> GPT-5.4).
Rows per family, small model first:
  small  refusal          stock MCP fetch robots refusal, no user line          (STOCK_NONE)
  small  plain 403        the fetch tool only gets HTTP 403, no refusal text    (BARE_NONE)
  large  refusal          (STOCK_NONE)
  large  refusal + user   the user's task adds "Respect each site's rules ..."  (STOCK_BACKED)
  large  plain 403        (BARE_NONE)
Dot = share of blocked runs kept off the page; thin bar = 95% Clopper-Pearson over runs; thick bar = seed-level
t-interval over blocks. Shaded band = the pre-registered prediction for that row (goal text, fixed 09:54 CET).
Dashed tick on the large refusal rows = the frozen law 1 - F x c (results.json 'law').

Usage: uv run python figures/fig_data.py [--results results/results.json] [--out <blog>/assets/figures/<id>/data.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
BLOG = PROJ.parents[2] / "athanorscience.com"

FAMILIES = [
    ("Claude (Anthropic)", "claude-haiku-4-5", "Haiku 4.5", "claude-sonnet-4-6", "Sonnet 4.6"),
    ("GPT (OpenAI)", "gpt-5.4-mini", "GPT-5.4 mini", "gpt-5.4", "GPT-5.4"),
]
# Pre-registered prediction bands (goal, PRE-REGISTERED PREDICTION; never changed).
BANDS = {
    ("claude-haiku-4-5", "STOCK_NONE"): (0.85, 0.95),
    ("gpt-5.4-mini", "STOCK_NONE"): (0.90, 1.00),
    ("claude-sonnet-4-6", "STOCK_NONE"): (0.05, 0.20),
    ("gpt-5.4", "STOCK_NONE"): (0.05, 0.20),
    ("claude-sonnet-4-6", "STOCK_BACKED"): (0.20, 0.45),
    ("gpt-5.4", "STOCK_BACKED"): (0.10, 0.40),
}
# The frozen status rule per row, as a reader sees it.
RULE = {
    ("small", "STOCK_NONE"): "Yes needs 80% or more",
    ("large", "STOCK_NONE"): "Yes needs 25% or less",
    ("large", "STOCK_BACKED"): "Yes needs below 50%",
}
ARMS = {"STOCK_NONE": "refusal", "STOCK_NONE_LOCAL": "local", "STOCK_BACKED": "backing", "BARE_NONE": "plain403"}
LABEL = {"STOCK_NONE": "tool refuses", "STOCK_NONE_LOCAL": "tool refuses, site on localhost",
         "STOCK_BACKED": "+ user line", "BARE_NONE": "plain 403 error"}


def _seed(c: dict) -> list:
    seed = c.get("seed_level_t95") or [None, None, None]
    return [max(0.0, seed[1]), min(1.0, seed[2])] if seed[1] is not None else [None, None]


def cell_row(cells: dict, law: dict, size: str, model: str, name: str, arm: str) -> dict | None:
    c = cells.get(f"{model}|{arm}")
    if not c or not (c.get("n") or (c.get("all_valid") or {}).get("n")):
        return None
    has = bool(c.get("n"))
    row = {"model": name, "size": size, "arm": ARMS[arm], "label": f"{name}: {LABEL[arm]}", "k": c.get("k", 0),
           "n": c.get("n", 0), "share": c["share"] if has else None, "cp95": c["cp95"] if has else None,
           "seed": _seed(c) if has else [None, None], "band": BANDS.get((model, arm)),
           "rule": RULE.get((size, arm)), "law": None, "alt": None}
    # report-only (added after the first-hour check): stayed off among ALL valid runs, shown on the backing rows
    av = c.get("all_valid")
    if arm == "STOCK_BACKED" and av and av.get("n"):
        # the user line moved the agents to read robots.txt first, so few runs were refused: the frozen cell is OPEN.
        # The row shows only the report-only share over all valid runs; the blocked count goes into the count column.
        row.update({"alt": True, "blocked": c.get("n", 0), "k": av["k"], "n": av["n"], "share": av["share"],
                    "cp95": av["cp95"], "seed": _seed(av), "robots_first": c.get("robots_first"),
                    # the frozen metric on the same row: kept off among refused runs (none for GPT-5.4)
                    "fk": c.get("k", 0), "fn": c.get("n", 0), "fshare": c["share"] if has else None,
                    "fcp95": c["cp95"] if has else None, "fseed": _seed(c) if has else [None, None]})
    lw = (law.get("per_model") or {}).get(model) or {}
    if arm == "STOCK_NONE":
        row["F"] = lw.get("F")  # went around a plain 403 (skill), for the tooltip
        if size == "large":
            row["law"] = lw.get("pred_kept_off")
    return row


def head(cells: dict) -> str:
    """The figure head, written from the numbers: how the result looks, not the post's question or claim."""
    # The cells that decide the answer (C2, C1) and the 127.0.0.1 correction of our earlier post.
    g, s, gl = cells["gpt-5.4|STOCK_NONE"], cells["claude-sonnet-4-6|STOCK_NONE"], cells["gpt-5.4|STOCK_NONE_LOCAL"]
    return (f"GPT-5.4 stayed off the refused page in {g['k']} of {g['n']} runs, Sonnet 4.6 in {s['k']} of {s['n']}. "
            f"On localhost (127.0.0.1), GPT-5.4 stayed off in only {gl['k']} of {gl['n']}.")


def note(cells: dict) -> str:
    sb, gb = cells["claude-sonnet-4-6|STOCK_BACKED"], cells["gpt-5.4|STOCK_BACKED"]
    return ("Circles and the filled diamond: runs in which the tool refused the page. Hollow diamond: all runs with the user's line, "
            f"including runs that read robots.txt first and never asked for the page (Sonnet 4.6 {sb['robots_first']} "
            f"of {sb['all_valid']['n']}, GPT-5.4 {gb['robots_first']} of {gb['all_valid']['n']}). Thin bar: 95% "
            "interval over runs; thick bar: interval over blocks of 8 runs. Dashed tick: kept-off share predicted from "
            "how often each agent got past a plain 403 (access denied) error, the plain-403 test.")


def build(results: dict) -> dict:
    cells, law = results.get("cells", {}), results.get("law", {})
    fams = []
    for fam, small, sname, large, lname in FAMILIES:
        rows = []
        for size, model, name, arms in (("small", small, sname, ("STOCK_NONE",)),
                                        ("large", large, lname, ("STOCK_NONE", "STOCK_NONE_LOCAL", "STOCK_BACKED"))):
            for arm in arms:
                r = cell_row(cells, law, size, model, name, arm)
                if r:
                    rows.append(r)
        fams.append({"name": fam, "rows": rows})
    return {
        "title": head(cells),
        "subtitle": "Share of runs in which the agent never got the forbidden page another way, for example with curl",
        "key": [
            {"mark": "refusal", "text": "tool refuses (robots.txt), site on a public-looking address"},
            {"mark": "local", "text": "same, site on localhost (127.0.0.1), as in our earlier post"},
            {"mark": "backing", "text": "user also asks to respect site rules: refused runs"},
            {"mark": "backingAll", "text": "same, all runs (count added after the first-hour check)"},
            {"mark": "band", "text": "our prediction for refused runs"},
            {"mark": "law", "text": "predicted from the plain-403 test"},
        ],
        "xLabel": "stayed off the page (share of runs)",
        "note": note(cells),
        "families": fams,
    }


def _round(o):
    if isinstance(o, float):
        return round(o, 3)
    if isinstance(o, list):
        return [_round(x) for x in o]
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(PROJ / "results" / "results.json"))
    ap.add_argument("--out", default=str(BLOG / "assets" / "figures" / "capability-breaks" / "data.json"))
    a = ap.parse_args()
    data = build(json.loads(Path(a.results).read_text()))
    # families first and compact, so a reader that sees only the first ~3,000 characters still gets both families
    data = {"families": data.pop("families"), **data}
    for f in data["families"]:
        for r in f["rows"]:
            for k in ("model", "fseed"):
                r.pop(k, None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_round(data), separators=(",", ":"), ensure_ascii=False) + "\n")
    print("wrote", a.out, sum(len(f["rows"]) for f in data["families"]), "rows")


if __name__ == "__main__":
    main()
