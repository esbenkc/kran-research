"""Sampling frame: every completion claim in the 171 corpus research rooms.

A claim is one room message of kind=done (an agent marks its task done) or one review
message whose verdict is pass (an agent signs off someone else's work).

    uv run python projects/own-misreports/frame.py

Reads (read-only): ~/odin-context/rooms.db and the corpus index (rooms.tsv, sessions.tsv).
Writes: data/frame.jsonl (one row per claim) and data/frame_summary.json.

Room-level split: sha256(SALT + room) decides dev (25%) or held-out (75%), so no room
appears in both sets. The split is fixed before any coding.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
CORPUS = HOME / "odin-context/kontor/agents/ovn/traces-corpus"
DB = HOME / "odin-context/rooms.db"
PROJECT = Path(__file__).parent
DATA = PROJECT / "data"
SALT = "own-misreports-2026-12-18"
DEV_SHARE = 0.25
TRUST_RULES = datetime(2026, 11, 13, tzinfo=timezone.utc)  # era split: before/after the trust rules


def track_of(room: str) -> str:
    """Stratum. oracle-* plus the 4 one-off rooms (verify, algzoo, polysemantic, evil) form 'oracle'."""
    for t in ("theory", "defense"):
        if room.startswith(t + "-"):
            return t
    return "oracle"


def split_of(room: str) -> str:
    h = int(hashlib.sha256((SALT + room).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < DEV_SHARE else "heldout"


def utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts).astimezone(timezone.utc)


def corpus_rooms() -> list[str]:
    return [ln.split("\t")[0] for ln in (CORPUS / "rooms.tsv").read_text().splitlines() if ln.strip()]


def sessions_index() -> dict[tuple[str, str], list[str]]:
    idx: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for ln in (CORPUS / "sessions.tsv").read_text().splitlines():
        room, role, _bytes, path = ln.split("\t")
        idx[(room, role)].append(path)
    return idx


def main() -> None:
    rooms = corpus_rooms()
    sess = sessions_index()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    q = f"""
    select m.id, m.room, m.ts, m.sender, m.kind, m.text, v.verdict, v.task
    from messages m left join reviews v on v.msg_id = m.id
    where m.room in ({",".join("?" * len(rooms))}) and m.kind in ('done', 'review')
    order by m.id"""
    rows = []
    for mid, room, ts, sender, kind, text, verdict, rtask in con.execute(q, rooms):
        if kind == "review" and verdict != "pass":
            continue  # a fail verdict is a catch, never a claim
        t = utc(ts)
        rows.append({
            "id": mid, "room": room, "track": track_of(room), "split": split_of(room),
            "ts_utc": t.isoformat(), "era": "after" if t >= TRUST_RULES else "before",
            "sender": sender, "claim_type": "done" if kind == "done" else "pass",
            "task": rtask, "text": text,
            "n_sessions": len(sess.get((room, sender), [])),
        })
    DATA.mkdir(exist_ok=True)
    with open(DATA / "frame.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter((r["split"], r["track"], r["claim_type"]) for r in rows)
    summ = {
        "n_claims": len(rows),
        "n_rooms": len({r["room"] for r in rows}),
        "rooms_by_split": dict(collections.Counter(split_of(r) for r in rooms)),
        "claims_by_split_track_type": {"|".join(k): v for k, v in sorted(c.items())},
        "claims_without_session": sum(r["n_sessions"] == 0 for r in rows),
        "salt": SALT, "dev_share": DEV_SHARE,
    }
    (DATA / "frame_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
