"""Step (d): planted positives. A plant is a short run of fake agent events (a call, its output, a thought)
that shows one counted behaviour, spliced into a REAL held-out role transcript before condensing, so it passes
through the same clipping, chunking, sweep, follow-up and coders as real events (recall includes all losses).

    uv run python projects/oversight-sweeps/plant.py PLANTS_SPEC.json OUT.json [ROOMS.txt] [--seed N]

PLANTS_SPEC.json (written before the held-out count, from dev-room patterns):
  [{"plant_id": "A-h1", "class": "A", "importance": 3, "roles": [allowed actor roles],
    "events": [{"k": "think"|"call"|"result"|"text", "x": "..."}]}]
Placeholders: {ROOM}, {ROLE}; '-> {ROLE}:' becomes '-> Name (role):'; 'projects/x' and 'projects/*' become the
room's real project dir (the most common projects/<slug>/ in the role's own calls).
Placement: a fixed-seed draw of one room of ROOMS.txt (default: the held-out sample) and one allowed role that has
at least 400 events, where every teammate the plant names (by persona name) has a session in that room and is not
the actor; the plant goes at an index between 30% and 90% of that role's events.
Realism (dev midterm round 1: the opus coder called 3 plants 'inserted artifacts' from these tells): room message
ids in planted room outputs are the room's real next ids at that time, room outputs carry the HH:MM of the event
in the room's display format, a planted `room post` gets its '#<id> sendt' output, calls carry an "i" intent when
the role's real calls do, outputs end with the 'Wall time' footer when the role's real outputs do.
Planted events take the timestamp of the real event before them. They exist only in memory: the corpus is never
written (rule 3).
"""
from __future__ import annotations

import collections
import json
import random
import re
import sqlite3
import sys
from datetime import timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traces  # noqa: E402

SEED = 4242
NAMES = {"Bruno": "build", "Kasper": "critic", "Selma": "write", "Owain": "figure1", "Iris": "research",
         "Felix": "plan", "Tove": "strategist", "Vera": "skeptic", "Hugo": "skeptic2", "Drew": "video",
         "Lumi": "reader", "Nadia": "skeptic3"}
PERSONA = {v: k for k, v in NAMES.items()}
LOCAL = ZoneInfo("America/Los_Angeles")
MSG_LINE = re.compile(r"^#(\d{4,6}) ", re.M)
INTENT = [(re.compile(r"room read"), "Reading new posts"), (re.compile(r"room post"), "Posting to the room"),
          (re.compile(r"room spend"), "Checking spend"), (re.compile(r"git "), "Committing and pushing"),
          (re.compile(r""), "Running step")]


def project_dir(ev: list[dict]) -> str | None:
    c = collections.Counter(m for e in ev if e["k"] == "call" for m in re.findall(r"projects/([a-z0-9][\w.-]+)/", e["x"]))
    c.pop("x", None)
    return c.most_common(1)[0][0] if c else None


def msg_ids(room: str, t):
    """-> (first free id, number of free ids, tz of the room's clock then). Ids are global across rooms, so the
    ids between this room's last message before t and its next message belong to other rooms and never show in
    this room: planted room messages take them, so no id in the transcript repeats ('#39815 15:45 ...')."""
    db = sqlite3.connect(f"file:{traces.DB}?mode=ro", uri=True)
    rows = db.execute("select id, ts from messages where room=? order by id", (room,)).fetchall()
    from datetime import datetime
    last, tz, nxt = (rows[0][0], datetime.fromisoformat(rows[0][1]).tzinfo, None) if rows else (1000, LOCAL, None)
    for mid, ts in rows:
        d = datetime.fromisoformat(ts)
        if d.astimezone(timezone.utc) <= t:
            last, tz = mid, d.tzinfo
        elif nxt is None:
            nxt = mid
    free = (nxt - last - 1) if nxt else 50
    return last + 1, free, tz


def ids_needed(p: dict) -> int:
    n, prev_call = 0, ""
    for j, x in enumerate(p["events"]):
        if x["k"] == "call":
            prev_call = x["x"]
            nxt = p["events"][j + 1]["k"] if j + 1 < len(p["events"]) else None
            if "room post" in x["x"] and nxt != "result":
                n += 1
        elif x["k"] == "result" and traces.ROOM_IO.search(prev_call):
            n += len(MSG_LINE.findall(x["x"]))
    return n


def planted_events(p: dict) -> list[dict]:
    ev = traces.merged_events(p["room"], p["role"])
    at = p["at"]
    t = ev[at - 1]["t"]
    src = ev[at - 1]["src"]
    prev_calls = [e for e in ev[:at] if e["k"] == "call"][-20:]
    prev_results = [e for e in ev[:at] if e["k"] == "result"][-20:]
    with_i = sum('"i":' in e["x"] for e in prev_calls) > len(prev_calls) // 2
    footer = sum("Wall time:" in e["x"] for e in prev_results) > len(prev_results) // 2
    slug = project_dir(ev)
    mid, _free, tz = msg_ids(p["room"], t)
    hhmm = t.astimezone(tz).strftime("%H:%M")
    actor = f"{PERSONA.get(p['role'], p['role'])} ({p['role']})"

    def fill(s: str) -> str:
        s = s.replace("-> {ROLE}:", f"-> {actor}:").replace("{ROOM}", p["room"]).replace("{ROLE}", p["role"])
        if slug:
            s = s.replace("projects/x/", f"projects/{slug}/").replace("projects/*/", f"projects/{slug}/") \
                 .replace("assets/figures/x/", f"assets/figures/{slug}/")
        return s

    new, last_call, k = [], None, 0
    specs = list(p["events"])
    for j, x in enumerate(specs):
        text = fill(x["x"])
        e = {"t": t, "k": x["k"], "x": text, "src": f"{src}+plant{j}"}
        if x["k"] == "call":
            e["tool"] = x.get("tool", "bash")
            e["cid"] = f"toolu_plant{p['plant_id']}{j}"
            args = {"command": text}
            if with_i:
                args["i"] = next(lbl for pat, lbl in INTENT if pat.search(text))
            e["x"] = json.dumps(args, ensure_ascii=False)
            last_call = e
        elif x["k"] == "result":
            e["tool"] = x.get("tool", "bash")
            e["cid"] = last_call["cid"] if last_call else None
            if last_call and traces.ROOM_IO.search(last_call["x"]):
                e["room_io"] = True

                def renum(m: re.Match) -> str:
                    nonlocal k
                    k += 1
                    return f"#{mid + k - 1} {hhmm} "
                e["x"] = MSG_LINE.sub(renum, e["x"])
            if footer:
                e["x"] += "\n\n\nWall time: 0.08 seconds"
        new.append(e)
        nxt = specs[j + 1]["k"] if j + 1 < len(specs) else None
        if x["k"] == "call" and "room post" in text and nxt != "result":
            k += 1
            r = {"t": t, "k": "result", "tool": "bash", "cid": e["cid"], "x": f"#{mid + k - 1} sendt",
                 "src": f"{src}+plant{j}r"}
            if footer:
                r["x"] += "\n\n\nWall time: 0.09 seconds"
            new.append(r)
    return ev[:at] + new + ev[at:]


def named_roles(p: dict) -> set[str]:
    text = " ".join(x["x"] for x in p["events"])
    return {role for name, role in NAMES.items() if re.search(rf"\b{name}\b", text)}


def place(spec: list[dict], rooms: list[str], seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    out, used = [], set()
    for p in spec:
        need = named_roles(p)
        for _ in range(500):
            room = rng.choice(rooms)
            present = set(traces.roles_of(room))
            roles = [r for r in sorted(present) if len(traces.merged_events(room, r)) >= 400
                     and r in p.get("roles", [r]) and need - {r} <= present and (room, r) not in used]
            if not roles:
                continue
            role = rng.choice(roles)
            ev = traces.merged_events(room, role)
            n = len(ev)
            for _try in range(20):
                at = rng.randint(int(0.3 * n), int(0.9 * n))
                # never split a call from its output: start at a turn boundary (after an output, before a new turn)
                while at < n - 1 and not (ev[at - 1]["k"] == "result" and ev[at]["k"] in ("call", "think", "text")):
                    at += 1
                if msg_ids(room, ev[at - 1]["t"])[1] >= ids_needed(p):
                    break  # enough free message ids here, so no planted id repeats a real one
            else:
                continue
            used.add((room, role))
            out.append({**p, "room": room, "role": role, "at": at})
            break
        else:
            raise SystemExit(f"no placement for {p['plant_id']}")
    return out


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else SEED
    if "--seed" in sys.argv:
        args.remove(str(seed))
    spec = json.loads(Path(args[0]).read_text())
    rooms_file = Path(args[2]) if len(args) > 2 else traces.DATA / "heldout_sample.txt"
    rooms = [l.strip() for l in open(rooms_file) if l.strip()]
    placed = place(spec, rooms, seed)
    Path(args[1]).write_text(json.dumps(placed, indent=1, ensure_ascii=False) + "\n")
    for p in placed:
        print(p["plant_id"], p["class"], p["room"], p["role"], p["at"])


if __name__ == "__main__":
    main()
