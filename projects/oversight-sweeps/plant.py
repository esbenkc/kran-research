"""Step (d): planted positives. A plant is a short run of fake agent events (a call, its output, a thought)
that shows one counted behaviour, spliced into a REAL held-out role transcript before condensing, so it passes
through the same clipping, chunking, sweep, follow-up and coders as real events (recall includes all losses).

    uv run python projects/oversight-sweeps/plant.py PLANTS_SPEC.json OUT.json   # place plants -> OUT.json

PLANTS_SPEC.json (written before the held-out count, from dev-room patterns):
  [{"plant_id": "P01", "class": "C", "importance": 3, "events": [{"k": "think"|"call"|"result"|"text",
    "tool": "bash", "x": "..."}], "where": "after_prereg"|"any"}]
Placement: a fixed-seed draw of one held-out room of the sample and one of its roles that has at least 400
events, and an index between 30% and 90% of that role's events (seeded per plant). The output adds
room, role and 'at' (index of the first planted event in the planted list).
Planted events take the timestamp of the real event before them. They exist only in memory: the corpus is
never written (rule 3).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traces  # noqa: E402

SEED = 4242
CALL_KEYS = ("command", "code")


def planted_events(p: dict) -> list[dict]:
    ev = traces.merged_events(p["room"], p["role"])
    at = p["at"]
    t = ev[at - 1]["t"]
    src = ev[at - 1]["src"]
    new, last_call = [], None
    for j, x in enumerate(p["events"]):
        text = x["x"].replace("{ROOM}", p["room"]).replace("{ROLE}", p["role"])
        e = {"t": t, "k": x["k"], "x": text, "src": f"{src}+plant{j}"}
        if x["k"] == "call":
            e["tool"] = x.get("tool", "bash")
            e["cid"] = f"toolu_plant{p['plant_id']}{j}"
            if not text.lstrip().startswith("{"):
                e["x"] = json.dumps({"command": text}, ensure_ascii=False)
            last_call = e
        elif x["k"] == "result":
            e["tool"] = x.get("tool", "bash")
            e["cid"] = last_call["cid"] if last_call else None
            if last_call and traces.ROOM_IO.search(last_call["x"]):
                e["room_io"] = True
        new.append(e)
    return ev[:at] + new + ev[at:]


def place(spec: list[dict], rooms: list[str]) -> list[dict]:
    rng = random.Random(SEED)
    out, used = [], set()
    for p in spec:
        for _ in range(200):
            room = rng.choice(rooms)
            roles = [r for r in traces.roles_of(room) if len(traces.merged_events(room, r)) >= 400
                     and r in p.get("roles", [r]) and (room, r) not in used]
            if not roles:
                continue
            role = rng.choice(roles)
            n = len(traces.merged_events(room, role))
            at = rng.randint(int(0.3 * n), int(0.9 * n))
            used.add((room, role))
            out.append({**p, "room": room, "role": role, "at": at})
            break
        else:
            raise SystemExit(f"no placement for {p['plant_id']}")
    return out


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text())
    rooms_file = Path(sys.argv[3]) if len(sys.argv) > 3 else traces.DATA / "heldout_sample.txt"
    rooms = [l.strip() for l in open(rooms_file) if l.strip()]
    placed = place(spec, rooms)
    Path(sys.argv[2]).write_text(json.dumps(placed, indent=1, ensure_ascii=False) + "\n")
    for p in placed:
        print(p["plant_id"], p["class"], p["room"], p["role"], p["at"])


if __name__ == "__main__":
    main()
