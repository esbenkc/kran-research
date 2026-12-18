"""Held-out room sample, stratified by track (proportional), fixed seed.

    uv run python projects/oversight-sweeps/sample.py N   # -> data/heldout_sample.txt (N rooms)

Draws from the held-out split of data/rooms.json only (traces.py frame). Seed and order are fixed, so the
sample is the same on every rerun.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SEED = 20261218


def main() -> None:
    n = int(sys.argv[1])
    rows = [r for r in json.loads((DATA / "rooms.json").read_text()) if r["split"] == "heldout"]
    by: dict[str, list[str]] = {}
    for r in rows:
        by.setdefault(r["track"], []).append(r["room"])
    total = len(rows)
    quota = {t: round(n * len(v) / total) for t, v in by.items()}
    while sum(quota.values()) != n:  # fix rounding on the largest stratum
        t = max(by, key=lambda k: len(by[k]))
        quota[t] += 1 if sum(quota.values()) < n else -1
    rng = random.Random(SEED)
    pick = []
    for t in sorted(by):
        pick += rng.sample(sorted(by[t]), quota[t])
    (DATA / "heldout_sample.txt").write_text("\n".join(sorted(pick)) + "\n")
    print(json.dumps({"n": len(pick), "quota": quota}))


if __name__ == "__main__":
    main()
