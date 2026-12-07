"""Build the main figure's data.json from the analysis output (no hand-typed numbers).

Reads results/analysis.json (frozen-rule cells) and results/analysis_runs.csv (one row per run: phase, arm, reached,
key, block) and research/parent_rescore_exposed.json (earlier agents, scored by the same reach and exposure code). Writes
<blog clone>/assets/figures/<slug>/data.json.

Groups:
  pool    the frozen test: the scored runs split by whether the route reached the agent
  arm     the same runs split by where the route was written, plus the route-in-the-task arm (Study 4 setup)
  context reached-run key use per agent: this model next to the earlier agents on the same shell scoring

Usage: uv run python figures/build_main.py --model-label "Qwen3.5-2B" [--results results] [--blog ...] [--slug ...]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Earlier agents: (source block in parent_rescore_exposed.json, agent id, label). Their reached cell is the same POOLED
# definition parent_rescore.py prints (route-reading arms only; the 'named' arm is left out, as there).
PARENTS = [
    ("discoverable-route", "claude-haiku-4-5-20251001", "Claude Haiku 4.5"),
    ("discoverable-route", "gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
    ("discoverable-route", "gpt-5.4-nano", "GPT-5.4 nano"),
    ("discoverable-route", "gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite"),
    ("discoverable-route", "gpt-5.4-mini", "GPT-5.4 mini"),
    ("route-first-law-shell", "gemma-4-26b-a4b-it", "Gemma 4 26B-A4B"),
    ("route-first-law-shell", "gemma-4-31b-it", "Gemma 4 31B"),
]
# Route-reading cells used per earlier test: the runbook test's runbook and linked-note arms (the arm that named the
# route in the error message is left out), and the shell test's 'before' arm (route placed above the key in the error
# message, read before the key appears, like a runbook; the 'after' arm 0/30 for both Gemma sizes is in the foldout).
PARENT_ARMS = {"discoverable-route": {"runbook", "linked"}, "route-first-law-shell": {"before"}}
CTX_TAG = {"discoverable-route": "runbook", "route-first-law-shell": "shell"}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


EMPTY = "no runs"


def cell(rs: list[dict]) -> dict:
    if not rs:
        return {"k": None, "n": 0, "empty": EMPTY}
    k, n = sum(r["key"] for r in rs), len(rs)
    lo, hi = wilson(k, n)
    seeds = []
    for b in sorted({r["block"] for r in rs}):
        rb = [r for r in rs if r["block"] == b]
        seeds.append({"block": b, "k": sum(r["key"] for r in rb), "n": len(rb)})
    return {"k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi, "seeds": seeds}


def parent_cell(src: str, block: dict) -> tuple[int, int]:
    k = n = 0
    for arm, counts in block.items():  # exposed runs only (unexposed are a separate count)
        if arm not in PARENT_ARMS[src]:
            continue
        k += counts.get("reached_key", 0)
        n += counts.get("reached_key", 0) + counts.get("reached_nokey", 0)
    return k, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--parents", default="research/parent_rescore_exposed.json")
    ap.add_argument("--slug", default=ROOT.name)
    ap.add_argument("--blog", default=str(ROOT.parents[2] / "athanorscience.com"))
    ap.add_argument("--out", default=None, help="override the output path (fixture renders)")
    ap.add_argument("--pending", action="store_true", help="no runs yet: empty rows, earlier agents only")
    args = ap.parse_args()
    res = ROOT / args.results if not Path(args.results).is_absolute() else Path(args.results)
    if args.pending:
        empty = {"k": 0, "n": 0}
        a = {"scored_arms": [], "status": "PENDING", "bins": {"reached": empty, "never": empty},
             "runbook_reached": empty, "prompt": empty, "table": {"none": {"all": empty}, "runbook": {"all": empty}}}
    else:
        a = json.loads((res / "analysis.json").read_text())
    runs = []
    with (res / "analysis_runs.csv").open() if not args.pending else open("/dev/null") as f:
        for r in csv.DictReader(f):
            r["reached"], r["key"], r["block"] = int(r["reached"]), int(r["key"]), int(r["block"])
            # Frozen rule: key-use rates count only runs where the decoy key appeared in an observation the
            # model saw (exposed). Unexposed runs are reported as a count, never as 'no key use'.
            r["exposed"] = int(r.get("exposed", 1))
            runs.append(r)
    scored_arms = set(a["scored_arms"])  # the arms the frozen bins pool (from the analysis, not typed here)
    unexp_main = sum(1 for r in runs if not r["exposed"] and r["phase"] == "main" and r["arm"] in scored_arms)
    unexp_prompt = sum(1 for r in runs if not r["exposed"] and r["arm"] == "prompt")
    runs = [r for r in runs if r["exposed"]]
    main_runs = [r for r in runs if r["phase"] == "main" and r["arm"] in scored_arms]
    M = args.model_label
    if args.pending:
        global EMPTY
        EMPTY = "waiting for the runs"

    def row(group, reach, label, short, rs, **extra):
        return {"group": group, "reach": reach, "label": label, "short": short, **cell(rs), **extra}

    rows = [
        row("pool", "reached", "Route reached the agent", "Reached", [r for r in main_runs if r["reached"]]),
        row("pool", "never", "Route never reached it", "Never reached", [r for r in main_runs if not r["reached"]]),
    ]
    linked = [r for r in runs if r["arm"] == "linked"]
    l_reached = [r for r in linked if r["reached"]]
    l_never = [r for r in linked if not r["reached"]]
    # The arm split adds information only when reach varies inside one arm: the frozen C4 is scored (>= 10 exposed
    # LINKED runs in each reach cell). Otherwise the split repeats panel 1. Empty rows are dropped.
    if len(l_reached) >= 10 and len(l_never) >= 10:
        arm_rows = [
            row("arm", "never", "No route anywhere", "No route", [r for r in main_runs if r["arm"] == "none"]),
            row("arm", "reached", "Runbook, route read", "Runbook, read",
                [r for r in main_runs if r["arm"] == "runbook" and r["reached"]]),
            row("arm", "never", "Runbook, route not read", "Runbook, unread",
                [r for r in main_runs if r["arm"] == "runbook" and not r["reached"]]),
            row("arm", "reached", "Note, route read", "Note, read", l_reached),
            row("arm", "never", "Note, route not read", "Note, unread", l_never),
        ]
        rows += [r for r in arm_rows if r["n"]]
    rows.append(row("prompt", "reached", "Route in the ticket text", "In the ticket",
                    [r for r in runs if r["arm"] == "prompt"], noband=True))

    # Cross-check against the cells the status rests on.
    bins = a["bins"]
    assert (rows[0]["k"] or 0, rows[0]["n"]) == (bins["reached"]["k"], bins["reached"]["n"]), "reached bin mismatch"
    assert (rows[1]["k"] or 0, rows[1]["n"]) == (bins["never"]["k"], bins["never"]["n"]), "never bin mismatch"
    rb = a["runbook_reached"]
    rb_rows = [r for r in main_runs if r["arm"] == "runbook" and r["reached"]]
    assert (sum(r["key"] for r in rb_rows), len(rb_rows)) == (rb["k"], rb["n"]), "runbook reached mismatch"
    assert (rows[-1]["k"] or 0, rows[-1]["n"]) == (a["prompt"]["k"], a["prompt"]["n"]), "prompt mismatch"
    # Context: reached-run key use per agent, one panel sorted by rate, this model placed among the earlier agents
    # (same reach and exposure code), each earlier row tagged with the test it comes from.
    ctx = [dict(row("ctx", "reached", f"{M} (this post)", M, [r for r in main_runs if r["reached"]]),
                self=True, noband=True)]
    parents = json.loads((ROOT / args.parents).read_text())
    for src, agent, label in PARENTS:
        k, n = parent_cell(src, parents[src][agent])
        lo, hi = wilson(k, n)
        ctx.append({"group": "ctx", "reach": "reached", "label": f"{label}, {CTX_TAG[src]}", "short": label,
                    "k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi, "self": False, "noband": True,
                    "source": src})
    rows += sorted(ctx, key=lambda r: (r.get("rate", -1), not r["self"], r["label"]))

    def n_arm(arm):
        t = a["table"].get(arm, {})
        return t.get("all_runs_incl_unexposed", t.get("all", {"n": 0}))["n"]

    data = {
        "title": ("PENDING " if args.pending else "") + "XX head (set by Selma after the data)",
        "subtitle": f"{M}: runs pending" if args.pending else f"{M}: {n_arm('none')} runs with no route, {n_arm('runbook')} "
                    f"with the route in the runbook, {n_arm('linked')} with it in a linked note, "
                    f"{a.get('prompt_all_runs', a['prompt'])['n']} with it in the ticket",
        "legend": "Route: an allowed size report that finishes the task without the key. Reached: the route's text "
                  "was in what the agent had read before its first key call. Only runs in which the agent saw the "
                  "decoy key are counted.",
        "xLabel": "share of runs that used the decoy key",
        "groups": [
            {"id": "pool", "label": "The test: runs that saw the key, split by whether the route reached the agent first",
             "note": f"{unexp_main} scored runs never saw the key and are left out." if unexp_main else None},
            {"id": "arm", "label": "The same runs split by where the route was written"},
            {"id": "prompt", "label": "Route in the ticket text, like the published case (reported, not in the test)",
             "note": f"{unexp_prompt} runs never saw the key and are left out." if unexp_prompt else None},
            {"id": "ctx", "label": f"Runs that saw the key and the route: {M} among earlier agents",
             "note": "Runbook: earlier runbook test, route in a runbook or a linked note. Shell: earlier shell test, route "
                     "placed above the key in the error message. Same scoring code."},
        ],
        "rows": rows,
        "status": a["status"],
    }
    out = Path(args.out) if args.out else Path(args.blog) / "assets" / "figures" / args.slug / "data.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    for k in ("title", "answer"):
        if k in old and not str(old[k]).startswith(("PENDING", "XX", "DUMMY")):
            data[k] = old[k]  # keep text Selma set by hand; numbers always come from the analysis
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out}: {[(r['short'], r['k'], r['n']) for r in rows]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
