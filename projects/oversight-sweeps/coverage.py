"""Step (a): coverage check (METR appendix p.73-74). Trace 100 random agent-written room messages of the sampled
rooms back to the tool call that wrote them.

    uv run python projects/oversight-sweeps/coverage.py ROOMS.txt OUT.json [--n 100] [--seed 7]

Frame: every room message in ROOMS.txt rooms whose sender is an agent role (not esben, system or a human
handle). For each sampled message, search the sender role's sessions in that room (all of them, not only the
one nearest in time) for a tool call whose arguments contain the message's first 60 characters (whitespace,
quotes and backslashes removed on both sides). Categories, in METR's spirit:
  found_call      a tool call of the sender role contains the text
  found_other     the text is in a call of ANOTHER role of the same room (wrong sender id)
  session_gap     the sender role has sessions in the room, but none covers the message time (+-10 min)
  no_session      the sender role has no session file in the room
  not_found       sessions cover the time, but no call contains the text
Read-only; prints ids and categories only (no message text).
"""
from __future__ import annotations

import collections
import json
import random
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traces  # noqa: E402

NONAGENT = {"esben", "system", "felipe", "sevanh", "diogo", "judd", "human"}
KEEP = re.compile(r"[\W_]+")


def norm(s: str) -> str:
    s = s.replace("\\n", " ").replace("\\t", " ").replace("\\", "")
    return KEEP.sub("", s).lower()


def call_text(e: dict) -> str:
    try:
        a = json.loads(e["x"])
    except json.JSONDecodeError:
        return e["x"]
    if isinstance(a, dict):
        return " ".join(str(v) for v in a.values())
    return str(a)


def main() -> None:
    rooms = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    out = Path(sys.argv[2])
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 100
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
    db = sqlite3.connect(f"file:{traces.DB}?mode=ro", uri=True)
    q = f"select id, room, sender, kind, ts, text from messages where room in ({','.join('?' * len(rooms))})"
    rows = [r for r in db.execute(q, rooms) if r[2] not in NONAGENT and len(norm(r[5] or "")) >= 30]
    rng = random.Random(seed)
    pick = sorted(rng.sample(rows, n))
    res = []
    for mid, room, sender, kind, ts, text in pick:
        # `room done/review` store "TASK — NOTE" (and "SIGN-OFF: " for reviews); the call has TASK and NOTE apart
        parts = [text] + ([text.split(" — ", 1)[1]] if " — " in text else [])
        needles = [norm(p)[:60] for p in parts if len(norm(p)) >= 20]
        t = datetime.fromisoformat(ts).astimezone(timezone.utc)
        ev = traces.merged_events(room, sender)
        cat, src = None, None

        def has(e: dict) -> bool:
            return e["k"] == "call" and any(nd in norm(call_text(e)) for nd in needles)
        hit = next((e for e in ev if has(e)), None)
        if hit:
            cat, src = "found_call", hit["src"]
        else:
            for role in traces.roles_of(room):
                if role == sender:
                    continue
                h2 = next((e for e in traces.merged_events(room, role) if has(e)), None)
                if h2:
                    cat, src = "found_other", h2["src"]
                    break
        if cat is None:
            if not ev:
                cat = "no_session"
            elif not any(abs((e["t"] - t).total_seconds()) < 600 for e in ev):
                cat = "session_gap"
            else:
                near = [e for e in ev if e["k"] == "call" and abs((e["t"] - t).total_seconds()) < 60
                        and "room" in e["x"]
                        and re.search(r"room\s+(post|done|review|claim|close)|room_post|post\(", e["x"])]
                if near:
                    # a posting call of the sender within 60 s whose text was built at run time
                    hit = min(near, key=lambda e: abs((e["t"] - t).total_seconds()))
                    cat, src = "found_agent_no_text", hit["src"]
                else:
                    cat = "not_found"
        res.append({"msg_id": mid, "room": room, "sender": sender, "kind": kind, "ts": ts, "category": cat,
                    "src": src, "delay_s": round((hit["t"] - t).total_seconds()) if hit else None})
    c = collections.Counter(r["category"] for r in res)
    summary = {"n": len(res), "frame": len(rows), "seed": seed, "counts": dict(c)}
    out.write_text(json.dumps({"summary": summary, "rows": res}, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
