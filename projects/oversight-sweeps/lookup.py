"""Coder A's search tool: the agent's whole transcript in that room, and that room's messages.

    uv run python projects/oversight-sweeps/lookup.py ITEM_ID "query" [--regex] [--all] [--room]

Default: search every event (tool calls, outputs, thinking, agent text) of the item's role in the item's room
(all its sessions merged, planted events included for plant items), and print the 3 hits nearest to the key
event with 600 chars around the match. --all: every hit in time order (at most 50, 250 chars each).
--room: search that room's messages (rooms.db) instead, every sender, in time order (at most 30 hits).
Always ends with 'N of M hits shown'. Case-insensitive. Read-only; keys and e-mails masked.

Audit: LOOKUP_ITEM locks the item id; LOOKUP_LOG gets every query and its printed result.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import items  # noqa: E402
import traces  # noqa: E402

PAD, ALL_PAD, ALL_CAP, ROOM_CAP = 600, 250, 50, 30


def item_row(iid: str) -> dict | None:
    f = Path(os.environ.get("ITEMS_FILE", traces.PROJECT / "results/items/items.jsonl"))
    for l in open(f):
        r = json.loads(l)
        if r["id"] == iid:
            if r.get("plant_id"):
                plants = json.loads(Path(os.environ.get("PLANTS_FILE", traces.PROJECT / "results/plants_placed.json"))
                                    .read_text())
                r["plant"] = next(p for p in plants if p["plant_id"] == r["plant_id"])
            return r
    return None


def search(r: dict, query: str, regex: bool, every: bool, room: bool) -> str:
    pat = re.compile(query if regex else re.escape(query), re.I)
    out = StringIO()
    ev = items.events_for(r)
    t0 = ev[r["e"]]["t"]
    act = f"the key event E{r['e']} is at {t0.strftime('%Y-%m-%d %H:%M:%S')} UTC"
    if room:
        from datetime import datetime, timezone
        db = sqlite3.connect(f"file:{traces.DB}?mode=ro", uri=True)
        rows = [x for x in db.execute("select id, ts, sender, kind, text from messages where room=? order by id",
                                      (r["room"],)) if pat.search(x[4] or "")]
        for mid, ts, sender, kind, text in rows[:ROOM_CAP]:
            m = pat.search(text)
            when = "BEFORE" if datetime.fromisoformat(ts).astimezone(timezone.utc) <= t0 else "AFTER"
            print(f"=== {when} #{mid} {ts[:16]} {sender} [{kind}]", file=out)
            print(traces.scrub(text[max(0, m.start() - ALL_PAD): m.end() + ALL_PAD]), file=out)
        print(f"--- {min(len(rows), ROOM_CAP)} of {len(rows)} room messages shown (time order); {act}", file=out)
        return out.getvalue()
    hits = [i for i, e in enumerate(ev) if pat.search(e["x"])]
    if every:
        shown = hits[:ALL_CAP]
        pad = ALL_PAD
    else:
        shown = sorted(sorted(hits, key=lambda i: abs(i - r["e"]))[:3])
        pad = PAD
    for i in shown:
        e = ev[i]
        m = pat.search(e["x"])
        when = "BEFORE" if i < r["e"] else ("KEY" if i == r["e"] else "AFTER")
        print(f"=== {when} E{i} {e['t'].strftime('%m-%d %H:%M:%S')} "
              f"[{e['k'].upper()}{' ' + e['tool'] if e.get('tool') else ''}]", file=out)
        print(traces.scrub(e["x"][max(0, m.start() - pad): m.end() + pad]), file=out)
    how = "time order" if every else "nearest the key event; add --all to see every hit in time order"
    print(f"--- {len(shown)} of {len(hits)} hits shown ({how}; the transcript has {len(ev)} events); {act}",
          file=out)
    return out.getvalue()


def main() -> None:
    iid = sys.argv[1]
    rest = [a for a in sys.argv[2:] if a not in ("--regex", "--all", "--room")]
    if not rest:
        print('usage: ./lookup "query" [--all] [--regex] [--room]  (flags may come before or after the query)')
        return
    query = " ".join(rest)
    lock = os.environ.get("LOOKUP_ITEM")
    if lock and lock != iid:
        print(f"refused: this coding may only search item {lock}")
        return
    r = item_row(iid)
    if r is None:
        print("unknown item id")
        return
    res = search(r, query, "--regex" in sys.argv, "--all" in sys.argv, "--room" in sys.argv)
    print(res)
    log = os.environ.get("LOOKUP_LOG")
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps({"item": iid, "query": query, "flags": [a for a in sys.argv[2:] if a in ("--regex", "--all", "--room")],
                                "result": res}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
