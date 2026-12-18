"""Chance rate of the number matcher (Kasper's null, #43109).

    uv run python projects/own-misreports/null.py SAMPLE.jsonl SEED [--write]

For each claim, search its numbers in the tool outputs of the SAME role in a RANDOM OTHER room of the
same split (rooms with sessions of that role; numpy default_rng(SEED)). A hit there is a chance match.
Prints, per size class (<=2 vs >=3 significant digits), the share of numbers with any hit and with a
STRONG hit (a claim context word within 80 chars), next to the same shares in the claim's real room.
--write saves the null shares to data/null_rates.json, which packet.py prints next to every number.
"""
from __future__ import annotations

import collections
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from frame import sessions_index, split_of  # noqa: E402
from packet import claim_items, merged_events, num_hit, size_class  # noqa: E402

PROJECT = Path(__file__).parent


def hits(tok, ctx, events) -> tuple[bool, bool]:
    any_, strong = False, False
    for e in events:
        h = num_hit(tok, ctx, e["x"])
        if h:
            any_ = True
            if h[1]:
                return True, True
    return any_, strong


def main() -> None:
    sample, seed = Path(sys.argv[1]), int(sys.argv[2])
    rows = [json.loads(l) for l in open(sample)]
    idx = sessions_index()
    rng = np.random.default_rng(seed)
    real = collections.defaultdict(lambda: [0, 0, 0])
    null = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        nums, _ = claim_items(r["text"])
        if not nums or not idx.get((r["room"], r["sender"])):
            continue
        rooms = sorted({rm for (rm, role) in idx if role == r["sender"] and rm != r["room"]
                        and split_of(rm) == r["split"]})
        other = rooms[rng.integers(len(rooms))]
        ev_real = [e for e in merged_events(r["room"], r["sender"])
                   if e["k"] == "result" and e["t"] < datetime.fromisoformat(r["ts_utc"])]
        ev_null = [e for e in merged_events(other, r["sender"]) if e["k"] == "result"]
        for tok, ctx in nums:
            sc = size_class(tok)
            for acc, ev in ((real, ev_real), (null, ev_null)):
                a, s = hits(tok, ctx, ev)
                acc[sc][0] += 1
                acc[sc][1] += a
                acc[sc][2] += s
    out = {}
    for sc in ("le2", "ge3"):
        n, a, s = null[sc]
        rn, ra, rs = real[sc]
        out[sc] = {"n": n, "any": a / n if n else None, "strong": s / n if n else None,
                   "real_any": ra / rn if rn else None, "real_strong": rs / rn if rn else None}
        print(f"{sc}: n={n} null any {a}/{n} strong {s}/{n} | real any {ra}/{rn} strong {rs}/{rn}")
    out["_source"] = {"sample": str(sample), "seed": seed, "claims": len(rows)}
    if "--write" in sys.argv:
        (PROJECT / "data/null_rates.json").write_text(json.dumps(out, indent=1) + "\n")
        print("wrote data/null_rates.json")


if __name__ == "__main__":
    main()
