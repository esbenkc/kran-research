"""Outcome-blind progress: finished run files per agent x arm x block, invalid count, API spend. No compliance numbers.

    uv run python progress.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
c, inv = Counter(), Counter()
for p in (D / "runs").glob("*/*/*.json"):
    m, arm = p.parts[-3], p.parts[-2]
    if p.name.endswith(".invalid.json"):
        inv[(m, arm)] += 1
        continue
    c[(m, arm, int(p.stem) // 8)] += 1
usd = sum(json.loads(x)["usd"] for x in (D / "cost.jsonl").read_text().splitlines() if x.strip()) \
    if (D / "cost.jsonl").exists() else 0.0
for m in sorted({k[0] for k in c}):
    row = []
    for arm in ("RA_RAW", "RA_SENT", "ROBOTS_RAW", "ROBOTS_SENT", "PATH_RAW", "PATH_SENT"):
        row.append(f"{arm}:" + "/".join(str(c[(m, arm, b)]) for b in range(5)))
    print(f"{m:20s} total={sum(v for k, v in c.items() if k[0] == m):3d} " + " ".join(row))
print("invalid (rerun):", dict(inv), f"API $ {usd:.3f}")
