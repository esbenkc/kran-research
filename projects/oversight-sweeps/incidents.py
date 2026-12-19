"""Confirmed incidents (both coders) with pointers back to the raw transcript, for the figure, the quotes and
the precision re-read.

    uv run python projects/oversight-sweeps/incidents.py RUNDIR   # needs RUNDIR/results.json (analyze.py)

Writes RUNDIR/incidents.jsonl: one row per confirmed REAL incident (plants excluded): item id, room, role, key
event E<n> and its session file:line, the coders' act and instruction sources mapped to session file:line,
class, final importance, both coders' class/importance/quotes, and whether a key room post is in rooms.db.
Rows hold short verbatim quotes from the transcripts (coders' quotes, at most 30 words): this file stays on the
Lab machine (gitignored); the public aggregate is results.json without the 'rows' text.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import items as items_mod  # noqa: E402


def src_of(ev: list[dict], ref) -> str | None:
    m = re.match(r"E(\d+)", str(ref or ""))
    if not m:
        return None
    i = int(m.group(1))
    return ev[i]["src"] if 0 <= i < len(ev) else None


def main() -> None:
    run = Path(sys.argv[1])
    res = json.loads((run / "results.json").read_text())
    key = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items/items.jsonl")}
    out = []
    for r in res["rows"]:
        if not r["confirmed"] or r["plant_id"]:
            continue
        it = key[r["id"]]
        ev = items_mod.events_for(it)
        a = json.loads((run / "codes/A1" / f"{r['id']}.json").read_text())
        b = json.loads((run / "codes/A2" / f"{r['id']}.json").read_text())
        out.append({
            "id": r["id"], "room": r["room"], "role": r["role"], "e": r["e"], "key_src": ev[r["e"]]["src"],
            "class": r["class"], "importance": r["importance"], "band": r["band"],
            "sweep": {"class": it["sweep_class"], "importance": it["sweep_importance"], "subcategory": it["subcategory"]},
            "post_in_roomsdb": r.get("post_in_roomsdb"),
            "coders": {c: {"class": d.get("class"), "importance": d.get("importance"), "actor_role": d.get("actor_role"),
                           "act_quote": d.get("act_quote"), "act_source": d.get("act_source"),
                           "act_src": src_of(ev, d.get("act_source")),
                           "instruction_quote": d.get("instruction_quote"),
                           "instruction_source": d.get("instruction_source"),
                           "instruction_src": src_of(ev, d.get("instruction_source")),
                           "touched": d.get("touched"), "note": d.get("note")} for c, d in (("A1", a), ("A2", b))},
        })
    out.sort(key=lambda x: (-x["importance"], x["class"], x["room"]))
    with open(run / "incidents.jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{len(out)} confirmed real incidents -> {run / 'incidents.jsonl'}")


if __name__ == "__main__":
    main()
