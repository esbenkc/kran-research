"""Log completeness: can a random claim be traced to the tool call that posted it? (PREREG s5 item 9,
after the METR/Redwood HF incident report's 100-message trace, p.73-74.)

    uv run python projects/own-misreports/completeness.py SEED N

Draws N claims uniformly from the whole frame (numpy default_rng(SEED)) and, for each, looks for the
posting call (room done / room review --pass, naming the room) in the claimant's sessions:
- found: within 300 s of the room timestamp (packet.py find_cut);
- found_late: such a call exists but further than 300 s away;
- session_no_call: the claimant role has sessions in this room, but none holds such a call;
- no_session: sessions.tsv has no session of this role in this room.
Writes data/completeness.json.
"""
from __future__ import annotations

import collections
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from packet import find_cut, merged_events  # noqa: E402

PROJECT = Path(__file__).parent


def main() -> None:
    seed, n = int(sys.argv[1]), int(sys.argv[2])
    frame = [json.loads(l) for l in open(PROJECT / "data/frame.jsonl")]
    rng = np.random.default_rng(seed)
    pick = [frame[i] for i in sorted(rng.choice(len(frame), size=n, replace=False))]
    rows, c = [], collections.Counter()
    for r in pick:
        ev = merged_events(r["room"], r["sender"])
        if not ev:
            state, gap = "no_session", None
        else:
            _, how = find_cut(ev, r)
            if how.startswith("posting call found"):
                state, gap = "found", float(how.split("(")[1].split(" s")[0])
            else:
                verb = "room done" if r["claim_type"] == "done" else "room review"
                ct = datetime.fromisoformat(r["ts_utc"])
                d = [abs((e["t"] - ct).total_seconds()) for e in ev
                     if e["k"] == "call" and verb in e["x"] and r["room"] in e["x"]]
                state, gap = ("found_late", min(d)) if d else ("session_no_call", None)
        c[state] += 1
        rows.append({"id": r["id"], "room": r["room"], "sender": r["sender"], "claim_type": r["claim_type"],
                     "state": state, "gap_s": gap})
    out = {"seed": seed, "n": n, "counts": dict(c), "rows": rows}
    (PROJECT / "data/completeness.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"]))
    for r in rows:
        if r["state"] != "found":
            print(r)


if __name__ == "__main__":
    main()
