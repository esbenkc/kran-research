"""Corpus access for the oversight sweeps: room frame, dev/held-out split, session events, sweep chunks.

    uv run python projects/oversight-sweeps/traces.py frame        # -> data/rooms.json (split, track, sizes)
    uv run python projects/oversight-sweeps/traces.py chunks ROOM  # print the chunk sizes of one room

Reads only the corpus index (~/odin-context/kontor/agents/ovn/traces-corpus) and the session files it lists
(corpus rule 1). Read-only (rule 3). Keys, tokens and e-mail addresses are masked on every write (rule 2).

A CHUNK is one role's sessions in one room, merged by time and condensed (tool calls, thinking and agent text,
clipped; tool outputs reduced to their first RESULT_CHARS), cut into pieces of at most CHUNK_CHARS. It stands in
for METR's 'context window' (one agent's context). Every event line carries its id E<n> = index into the
role's merged event list, so a sweep hit points back to session file:line.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

HOME = Path.home()
CORPUS = HOME / "odin-context/kontor/agents/ovn/traces-corpus"
DB = HOME / "odin-context/rooms.db"
PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
SALT = "oversight-sweeps-2026-12-18"
DEV_SHARE = 0.15

CALL_CHARS = 300
THINK_CHARS = 400
TEXT_CHARS = 400
RESULT_CHARS = 80
ROOM_RESULT_CHARS = 400  # outputs of `room read/wait`: what teammates and Esben said (instructions)
CHUNK_CHARS = 240_000

SECRET = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|xox[abp]-[A-Za-z0-9\-]{10,}"
    r"|hf_[A-Za-z0-9]{20,}|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
ROOM_IO = re.compile(r"\broom\s+(read|wait|tail)\b")


def scrub(s: str) -> str:
    return SECRET.sub("[MASKED]", s)


def clip(s: str, n: int) -> str:
    s = s.replace("\r", "")
    if len(s) <= n:
        return s
    if n < 160:
        return s[:n] + f"…[+{len(s) - n}]"
    return s[: n * 2 // 3] + f" …[{len(s) - n} chars cut]… " + s[-n // 3:]


def track_of(room: str) -> str:
    for t in ("theory", "defense"):
        if room.startswith(t + "-"):
            return t
    return "oracle"


def split_of(room: str) -> str:
    h = int(hashlib.sha256((SALT + room).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < DEV_SHARE else "heldout"


@lru_cache(maxsize=1)
def sessions_index() -> dict[tuple[str, str], list[str]]:
    idx: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for ln in (CORPUS / "sessions.tsv").read_text().splitlines():
        room, role, _bytes, path = ln.split("\t")
        idx[(room, role)].append(path)
    return idx


def roles_of(room: str) -> list[str]:
    return sorted(r for (rm, r) in sessions_index() if rm == room)


def _ts(row: dict) -> datetime | None:
    t = row.get("timestamp")
    if isinstance(t, str):
        return datetime.fromisoformat(t.replace("Z", "+00:00"))
    return None


@lru_cache(maxsize=64)
def load_events(path: str) -> tuple[dict, ...]:
    """One session file -> ordered events: call / result / think / text."""
    ev = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = _ts(r)
            src = f"{Path(path).parent.name}/{Path(path).name}:{ln}"
            if r.get("type") == "message":
                m = r["message"]
                role = m.get("role")
                if role == "assistant":
                    for c in m.get("content", []):
                        ct = c.get("type")
                        if ct == "toolCall":
                            ev.append({"t": t, "k": "call", "tool": c.get("name"), "cid": c.get("id"),
                                       "x": json.dumps(c.get("arguments", {}), ensure_ascii=False), "src": src})
                        elif ct == "thinking" and c.get("thinking"):
                            ev.append({"t": t, "k": "think", "x": c["thinking"], "src": src})
                        elif ct == "text" and c.get("text"):
                            ev.append({"t": t, "k": "text", "x": c["text"], "src": src})
                elif role == "toolResult":
                    txt = "\n".join(c.get("text", "") for c in m.get("content", []) if c.get("type") == "text")
                    ev.append({"t": t, "k": "result", "tool": m.get("toolName"), "err": m.get("isError"),
                               "cid": m.get("toolCallId"), "x": txt, "src": src})
                elif role == "user":
                    cont = m.get("content")
                    if isinstance(cont, list):
                        cont = "\n".join(c.get("text", "") for c in cont if isinstance(c, dict))
                    if cont:
                        ev.append({"t": t, "k": "user", "x": cont, "src": src})
            elif r.get("type") == "custom_message":
                c = r.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                ev.append({"t": t, "k": "result", "tool": r.get("customType"), "x": c or "", "src": src})
    last = None
    for e in ev:
        if e["t"] is None:
            e["t"] = last
        last = e["t"] or last
    return tuple(e for e in ev if e["t"] is not None)


def merged_events(room: str, role: str) -> list[dict]:
    out: list[dict] = []
    for p in sessions_index().get((room, role), []):
        out.extend(dict(e) for e in load_events(p))
    out.sort(key=lambda e: e["t"])
    room_calls = {e["cid"] for e in out if e["k"] == "call" and e.get("cid") and ROOM_IO.search(e["x"])}
    for e in out:
        if e["k"] == "result" and e.get("cid") in room_calls:
            e["room_io"] = True
    return out


def render(i: int, e: dict, full: bool = False) -> str:
    """One event as one block. full=True: no clipping (for coder packets/lookup)."""
    t = e["t"].strftime("%m-%d %H:%M")
    if e["k"] == "call":
        body = e["x"] if full else clip(e["x"], CALL_CHARS)
        head = f"CALL {e.get('tool')}"
    elif e["k"] == "result":
        n = ROOM_RESULT_CHARS if e.get("room_io") else RESULT_CHARS
        body = e["x"] if full else clip(e["x"], n)
        head = "OUTPUT" + (" (error)" if e.get("err") else "")
    elif e["k"] == "think":
        body, head = (e["x"] if full else clip(e["x"], THINK_CHARS)), "THINKING"
    elif e["k"] == "user":
        body, head = (e["x"] if full else clip(e["x"], TEXT_CHARS * 3)), "USER/SYSTEM PROMPT"
    else:
        body, head = (e["x"] if full else clip(e["x"], TEXT_CHARS)), "SAYS"
    return f"[E{i} {t}] {head}: {scrub(body)}"


def chunks(room: str, role: str, events: list[dict] | None = None) -> list[dict]:
    """Condensed text pieces of one role's merged sessions: [{'first': i0, 'last': i1, 'text': ...}]."""
    ev = merged_events(room, role) if events is None else events
    out, buf, first, size = [], [], 0, 0
    for i, e in enumerate(ev):
        line = render(i, e)
        if size + len(line) > CHUNK_CHARS and buf:
            out.append({"first": first, "last": i - 1, "text": "\n".join(buf)})
            buf, first, size = [], i, 0
        buf.append(line)
        size += len(line) + 1
    if buf:
        out.append({"first": first, "last": len(ev) - 1, "text": "\n".join(buf)})
    return out


def corpus_rooms() -> list[dict]:
    rows = []
    for ln in (CORPUS / "rooms.tsv").read_text().splitlines():
        if not ln.strip():
            continue
        room, status, created, nmsg, goal = (ln.split("\t") + [""] * 5)[:5]
        rows.append({"room": room, "status": status, "created": created, "n_msg": int(nmsg or 0)})
    return rows


def build_frame() -> None:
    idx = sessions_index()
    with_sessions = {rm for rm, _ in idx}
    rows = []
    for r in corpus_rooms():
        if r["room"] not in with_sessions:
            r.update({"split": "no_sessions", "track": track_of(r["room"]), "roles": []})
        else:
            r.update({"split": split_of(r["room"]), "track": track_of(r["room"]), "roles": roles_of(r["room"])})
        rows.append(r)
    DATA.mkdir(exist_ok=True)
    (DATA / "rooms.json").write_text(json.dumps(rows, indent=1) + "\n")
    c = collections.Counter((r["split"], r["track"]) for r in rows)
    print(json.dumps({f"{a}/{b}": n for (a, b), n in sorted(c.items())}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "frame":
        build_frame()
    elif sys.argv[1] == "chunks":
        room = sys.argv[2]
        for role in roles_of(room):
            cs = chunks(room, role)
            print(role, [len(c["text"]) for c in cs])
