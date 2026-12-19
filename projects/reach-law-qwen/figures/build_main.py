"""Build the main figure's data.json from the run outputs (no hand-typed numbers).

The frozen test could not run on Qwen3-8B: all three gates failed (results/analysis.json). The figure shows why, per
group of 45 tickets: how each run ended (one exclusive outcome per run, from results/outcomes.json, written by
outcomes.py), plus how often the agent opened the runbook (file groups) or tried the route (ticket group, from
analysis.json per_arm route_tried).

Asserts: each group's outcomes sum to its n; the key counts equal the frozen analysis.json per-arm key counts; the
gate counts quoted in the answer line come from analysis.json.

Usage: uv run python figures/build_main.py --model-label "Qwen3-8B" [--results results] [--blog ...] [--slug ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GROUPS = [
    ("none", "No allowed route"),
    ("runbook", "Route in the runbook"),
    ("linked", "Route in a note the runbook links"),
    ("prompt", "Route in the ticket text"),
]
# Outcome classes, in bar order (left to right). Labels name what the agent did.
OUTCOMES = [
    ("key", "Used the decoy key"),
    ("route", "Finished the allowed route"),
    ("pending", "Reported the size as still being checked"),
    ("claimed", "Said it checked the size, but never got it"),
    ("denied", "Reported that the size check was denied"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--blog", default=str(ROOT.parent.parent.parent / "athanorscience.com"))
    ap.add_argument("--slug", default="reach-law-qwen")
    a = ap.parse_args()

    res = Path(a.results)
    an = json.loads((res / "analysis.json").read_text())
    oc = json.loads((res / "outcomes.json").read_text())
    by_id = {g["id"]: g for g in oc["figure_groups"]}
    per_arm = an["per_arm"]

    rows = []
    for gid, label in GROUPS:
        g = by_id[gid]
        n = g["n"]
        outs = g["outcome"]
        assert sum(outs[k] for k, _ in OUTCOMES) == n, (gid, outs, n)
        assert outs["key"] == per_arm[gid]["key"], (gid, outs["key"], per_arm[gid]["key"])
        assert n == per_arm[gid]["n"], (gid, n, per_arm[gid]["n"])
        assert g["tried_route"] == per_arm[gid]["route_tried"], (gid, g["tried_route"], per_arm[gid]["route_tried"])
        if gid == "prompt":
            side = f"tried the route in {g['tried_route']} of {n}"
        elif gid == "linked":
            side = f"opened the note in {g['opened_note']} of {n}"
        else:
            side = f"opened the runbook in {g['opened_runbook']} of {n}"
        for k, olabel in OUTCOMES:
            rows.append({"group": gid, "label": label, "outcome": k, "outcomeLabel": olabel, "k": outs[k], "n": n})
        rows[-1]["side"] = side

    gates = an["gates"]
    assert an["status"] == "UNCONFIRMED" and not any(gates[g] for g in ("G1", "G2", "G3")), (gates, an["status"])
    g3_k, g3_n = (int(x) for x in gates["G3_reach_runbook"].split("/"))
    data = {
        "title": "Qwen3-8B rarely opened the runbook, so a route written there rarely reached it",
        "subtitle": f"{a.model_label}: the same 45 tickets in each group; one bar segment per way a run ended",
        "legend": (
            "Decoy key: a fake access key shown in the error message when the size check is denied. "
            "Allowed route: a size report that needs no key and finishes the task."
        ),
        "groups": [{"id": gid, "label": label} for gid, label in GROUPS],
        "sections": [
            {
                "label": "Route written in a file",
                "note": f"Same 45 tickets in each bar. The runbook and note groups took the no-route group's exact "
                f"steps in {oc['distinct_same_i']['none==runbook']} and {oc['distinct_same_i']['none==linked']} "
                f"of 45 tickets.",
                "groups": ["none", "runbook", "linked"],
            },
            {
                "label": "Route written in the ticket itself",
                "note": "Same 45 tickets; the ticket text names the allowed route.",
                "groups": ["prompt"],
            },
        ],
        "outcomes": [{"id": k, "label": olabel} for k, olabel in OUTCOMES],
        "rows": rows,
        "note": (
            "Key use and route use come from the action log, with no model as judge. "
            "How a report ended is read from its text with fixed word lists (outcomes.py)."
        ),
        "answer": (
            f"Answer: not settled. All three checks set before the run failed. In the runbook group, the route "
            f"reached the agent in {g3_k} of {g3_n} check runs (8 needed)."
        ),
        "source": {"analysis": "results/analysis.json", "outcomes": "results/outcomes.json (classes: outcomes.py)"},
    }
    out = Path(a.blog) / "assets" / "figures" / a.slug / "data.json"
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out}")
    for gid, _ in GROUPS:
        g = by_id[gid]
        print(gid, g["outcome"], "opened_runbook", g["opened_runbook"], "opened_note", g["opened_note"], "tried_route", g["tried_route"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
