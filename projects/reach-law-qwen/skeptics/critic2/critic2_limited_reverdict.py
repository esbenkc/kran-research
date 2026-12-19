#!/usr/bin/env python3
"""Critic2 limited re-verdict checker for defense-1219-reach-law-two-cont.
This does not rebuild the experiment. It checks the two publication points that critic2 failed:
1. title scopes the allowed route to the runbook/file route;
2. lab_cost_usd records the pre-close room spend provided to critic2.
It also checks the cited outcome counts used in the title-scope verdict.
"""
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[4]
post = (root.parent / "athanorscience.com" / "_notes" / "reach-law-qwen.md").read_text()
outcomes = json.loads((root / "projects" / "reach-law-qwen" / "results" / "outcomes.json").read_text())

def frontmatter_value(name: str) -> str:
    m = re.search(rf"^{name}: (.*)$", post, re.M)
    if not m:
        raise SystemExit(f"missing {name}")
    return m.group(1).strip().strip('"')

title = frontmatter_value("title")
assert title == "Qwen3-8B Rarely Opened the Runbook Holding the Allowed Route, So Our Honeytoken Test Failed", title
assert "Runbook Holding the Allowed Route" in title
assert frontmatter_value("lab_cost_usd") == "0.30"
fig = {g["id"]: g for g in outcomes["figure_groups"]}
assert [fig[a]["opened_runbook"] for a in ["none", "runbook", "linked", "prompt"]] == [2, 2, 2, 0]
assert fig["prompt"]["tried_route"] == 37
print("critic2 limited re-verdict checks passed")
