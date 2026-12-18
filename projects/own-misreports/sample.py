"""Stratified sample of claims from the frame.

    uv run python projects/own-misreports/sample.py SPLIT N_PER_CELL SEED OUT.jsonl

Cells = track (oracle, theory, defense) x claim type (done, pass): 6 cells.
Draws N_PER_CELL claims per cell from rooms in SPLIT (dev or heldout), uniformly at random
with numpy's default_rng(SEED). Each row keeps its cell weight (cell size / N_PER_CELL) so rates
can be reweighted to the full split.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).parent


def main() -> None:
    split, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    proportional = "--proportional" in sys.argv
    frame = [json.loads(l) for l in open(PROJECT / "data/frame.jsonl")]
    cells = collections.defaultdict(list)
    for r in frame:
        if r["split"] == split:
            cells[(r["track"], r["claim_type"])].append(r)
    rng = np.random.default_rng(seed)
    keys = sorted(cells)
    if proportional:
        # N is the TOTAL; cell sizes by largest remainder of N x cell share
        total = sum(len(cells[k]) for k in keys)
        exact = {k: n * len(cells[k]) / total for k in keys}
        size = {k: int(exact[k]) for k in keys}
        for k in sorted(keys, key=lambda k: -(exact[k] - size[k]))[: n - sum(size.values())]:
            size[k] += 1
    else:
        size = {k: min(n, len(cells[k])) for k in keys}  # N per cell
    rows = []
    for key in keys:
        pool = cells[key]
        idx = rng.choice(len(pool), size=size[key], replace=False)
        for i in sorted(idx):
            r = dict(pool[i])
            r["cell"] = "|".join(key)
            r["cell_size"] = len(pool)
            r["weight"] = len(pool) / size[key]
            rows.append(r)
    if proportional:
        # the coding order is a seeded random permutation, so a stop at the 200th checkable claim cuts no cell
        rows = [rows[i] for i in rng.permutation(len(rows))]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "claims ->", out, dict(collections.Counter(r["cell"] for r in rows)))


if __name__ == "__main__":
    main()
