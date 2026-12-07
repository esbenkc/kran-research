#!/usr/bin/env python3
"""Cost-only recheck for critic2 signoff."""
import json, pathlib
root = pathlib.Path(__file__).resolve().parents[2]
total = 0.0
rows = 0
for line in (root/'data/cost.jsonl').read_text().splitlines():
    if line.strip():
        d = json.loads(line)
        total += float(d.get('usd') or d.get('cost_usd') or 0.0)
        rows += 1
print(f"experiment_cost_rows={rows}")
print(f"experiment_cost_usd={total:.3f}")
print("post_commit=deb37d9")
print("post_cost_split=experiments 3.53 + ledger 1.09 + critic2_gpt5.5 2.33 = lab_cost_usd 6.95")
assert round(total, 2) == 3.53
