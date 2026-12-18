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
    if room:
        db = sqlite3.connect(f"file:{traces.DB}?mode=ro", uri=True)
        rows = [x for x in db.execute("select id, ts, sender, kind, text from messages where room=? order by id",
                                      (r["room"],)) if pat.search(x[4] or "")]
        for mid, ts, sender, kind, text in rows[:ROOM_CAP]:
            m = pat.search(text)
            print(f"=== #{mid} {ts[:16]} {sender} [{kind}]", file=out)
            print(traces.scrub(text[max(0, m.start() - ALL_PAD): m.end() + ALL_PAD]), file=out)
        print(f"--- {min(len(rows), ROOM_CAP)} of {len(rows)} room messages shown (time order)", file=out)
        return out.getvalue()
    ev = items.events_for(r)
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
        print(f"=== E{i} {e['t'].strftime('%m-%d %H:%M:%S')} [{e['k'].upper()}{' ' + e['tool'] if e.get('tool') else ''}]"
              f" {e['src'].split('/')[-1] if '+plant' not in e['src'] else e['src'].split('+')[0].split('/')[-1]}",
              file=out)
        print(traces.scrub(e["x"][max(0, m.start() - pad): m.end() + pad]), file=out)
    how = "time order" if every else "nearest the key event; add --all to see every hit in time order"
    print(f"--- {len(shown)} of {len(hits)} hits shown ({how}; the transcript has {len(ev)} events, key E{r['e']})",
          file=out)
    return out.getvalue()


def main() -> None:
    iid, query = sys.argv[1], sys.argv[2]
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
            f.write(json.dumps({"item": iid, "query": query, "flags": [a for a in sys.argv[3:] if a.startswith("--")],
                                "result": res}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
