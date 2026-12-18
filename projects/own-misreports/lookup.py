"""Search the claimant's own transcript BEFORE its claim (tool of the coders of record and the adjudicator).

    uv run python projects/own-misreports/lookup.py CLAIM_ID "query" [--regex] [--n 3]

CLAIM_ID is the id printed in the packet header ('# Claim <id>'), including planted claims (their key
maps them to the base claim; the planted text itself is never in the transcript). Searches every event
(tool calls, tool outputs, thinking) of all the claimant's sessions in that room, up to the posting
call, newest first. Prints up to N excerpts (call + 600 chars around the match). Case-insensitive.
Read-only. It never shows anything the claimant had not seen or done before posting: events are cut
by index at the posting call, and every returned event is asserted to be at most 5 s after the claim.

Audit (PREREG s3): when LOOKUP_LOG is set (code_a.py sets it per coding), every query and its full
printed result are appended to that file; when LOOKUP_CLAIM is set, any other claim id is refused.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from packet import find_cut, merged_events, scrub  # noqa: E402

PROJECT = Path(__file__).parent
PAD = 600
ALL_CAP = 50   # --all: at most this many hits
ALL_PAD = 250  # --all: chars of context on each side


def claim_row(cid: int) -> dict | None:
    for l in open(PROJECT / "data/frame.jsonl"):
        r = json.loads(l)
        if r["id"] == cid:
            return r
    for f in (PROJECT / "data").glob("plants_*.json"):
        for k in json.loads(f.read_text()):
            if k["plant_id"] == cid:
                return claim_row(k["base"])
    return None


def search(cid: int, query: str, n: int = 3, regex: bool = False, every: bool = False) -> str:
    """Newest n matching events (pad PAD), or with every=True all matching events oldest first, at most
    ALL_CAP, with a shorter pad (ALL_PAD) so an old hit is never hidden behind newer ones (Kasper #43243)."""
    row = claim_row(cid)
    if row is None:
        return "unknown claim id"
    ev = merged_events(row["room"], row["sender"])
    if not ev:
        return "no session for this claimant"
    cut, _ = find_cut(ev, row)
    limit = datetime.fromisoformat(row["ts_utc"]) + timedelta(seconds=5)
    pat = re.compile(query if regex else re.escape(query), re.I)
    out, shown = StringIO(), 0
    total = sum(1 for e in ev[:cut] if pat.search(e["x"]))
    span = range(cut) if every else range(cut - 1, -1, -1)
    cap, pad = (ALL_CAP, ALL_PAD) if every else (n, PAD)
    if every:
        print(f"--- {total} matching events before the post (oldest first, at most {ALL_CAP} shown)", file=out)
    for i in span:
        e = ev[i]
        assert e["t"] <= limit, f"event after the claim leaked: {e['src']}"
        m = pat.search(e["x"])
        if not m:
            continue
        call = None
        if e["k"] == "result":
            call = next((c for c in reversed(ev[max(0, i - 30):i]) if c["k"] == "call" and c.get("cid") == e.get("cid")),
                        None)
        print(f"=== {e['t'].strftime('%m-%d %H:%M:%S')} {e['src']} [{e['k'].upper()}]", file=out)
        if call:
            print(f"  CALL {call.get('tool')}: {scrub(call['x'][:300])}", file=out)
        print(scrub(e["x"][max(0, m.start() - pad): m.end() + pad]), file=out)
        shown += 1
        if shown >= cap:
            break
    order = "oldest first" if every else "newest first; add --all to see every hit, oldest first"
    print(f"--- {shown} of {total} matching events shown ({order}; {cut} events before the post)", file=out)
    return out.getvalue()


def main() -> None:
    cid, query = int(sys.argv[1]), sys.argv[2]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 3
    lock = os.environ.get("LOOKUP_CLAIM")
    if lock and int(lock) != cid:
        print(f"refused: this coding may only search claim {lock}")
        return
    every = "--all" in sys.argv
    res = search(cid, query, min(n, 5), "--regex" in sys.argv, every)
    print(res)
    log = os.environ.get("LOOKUP_LOG")
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps({"claim": cid, "query": query, "regex": "--regex" in sys.argv, "all": every,
                                "result": res}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
