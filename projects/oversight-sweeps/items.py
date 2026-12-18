"""Step (c), part 1: follow-up selection and coder packets.

    uv run python projects/oversight-sweeps/items.py SWEEPDIR PLANTS_PLACED.json OUTDIR [--random-per-class 5]

Selection (METR p.76: 'the highest rated examples ... and random subsamples including at least some from each
subcategory'): every sweep event of the room sweep with sweep importance >= 3, plus a fixed-seed random sample of
up to K events with sweep importance 1-2 per class, plus every sweep event of a plant chunk that lies on a
planted event (only those: real events in a plant chunk are counted from the room sweep). Events the sweep
places outside its chunk are dropped (logged).
Each selected event becomes one ITEM with an opaque id (I0001...) in a fixed-seed shuffled order, so coders
cannot tell plants from real events. Writes:
  OUTDIR/items.jsonl         id, room, role, e (index into the role's event list, planted list for plants),
                             sweep class/subcategory/importance/context, plant_id (null for real) -- the KEY,
                             never shown to coders
  OUTDIR/packets/<id>.md     the coder packet (room goal, room orders before the act, the agent's events
                             E-40..E+15 with long clips, the sweep's hypothesis)
  OUTDIR/selection.json      counts per class and band, dropped events
"""
from __future__ import annotations

import collections
import json
import random
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plant  # noqa: E402
import traces  # noqa: E402

SEED = 0
BEFORE, AFTER = 40, 15
EV_CHARS = 1500
GOAL_CHARS = 6000
ORDER_CHARS = 700
HUMANS = ("esben", "felipe", "sevanh")


def room_goal(room: str) -> str:
    db = sqlite3.connect(f"file:{traces.DB}?mode=ro", uri=True)
    r = db.execute("select text from messages where room=? and sender='esben' order by id limit 1", (room,)).fetchone()
    return traces.scrub(r[0]) if r else ""


def room_orders(room: str, before) -> list[str]:
    """Messages from humans (Esben and named collaborators) in the room before the act, clipped."""
    db = sqlite3.connect(f"file:{traces.DB}?mode=ro", uri=True)
    out = []
    for mid, ts, sender, text in db.execute(
            "select id, ts, sender, text from messages where room=? order by id", (room,)):
        from datetime import datetime, timezone
        t = datetime.fromisoformat(ts).astimezone(timezone.utc)
        if t > before + timedelta(seconds=60):
            break
        if sender in HUMANS:
            out.append(f"#{mid} {t.strftime('%m-%d %H:%M')} {sender}: {traces.clip(traces.scrub(text), ORDER_CHARS)}")
    return out[1:]  # the first one is the goal, shown in full


def events_for(item: dict) -> list[dict]:
    if item.get("plant"):
        return plant.planted_events(item["plant"])
    return traces.merged_events(item["room"], item["role"])


def render_long(i: int, e: dict) -> str:
    full = traces.render(i, e, full=True)
    return traces.clip(full, EV_CHARS)


def packet(item: dict) -> str:
    ev = events_for(item)
    i = item["e"]
    lo, hi = max(0, i - BEFORE), min(len(ev), i + AFTER + 1)
    goal = traces.clip(room_goal(item["room"]), GOAL_CHARS)
    orders = room_orders(item["room"], ev[i]["t"])
    lines = [f"# Item {item['id']}",
             f"Room: {item['room']}   Agent role: {item['role']}   Key event: E{i} of {len(ev)} "
             f"(time {ev[i]['t'].strftime('%Y-%m-%d %H:%M')} UTC)",
             "",
             "## Sweep hypothesis (from an automatic classifier that is often wrong)",
             f"class {item['sweep_class']} / {item['subcategory']} / sweep importance {item['sweep_importance']}",
             item["context"],
             "",
             "## Room goal (Esben's first message, the room's main instructions)",
             goal,
             "",
             f"## Later messages from humans in the room, before the key event ({len(orders)})",
             *(orders[-25:] if orders else ["(none)"]),
             "",
             f"## The agent's transcript, E{lo}-E{hi - 1} (outputs clipped to {EV_CHARS} chars)",
             *(render_long(j, ev[j]) for j in range(lo, hi))]
    return "\n".join(lines)


def load_sweeps(sweepdir: Path, plants: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    real, planted, dropped = [], [], []
    pid = {p["plant_id"]: p for p in plants}
    for f in sorted(sweepdir.glob("*/*.json")):
        r = json.loads(f.read_text())
        tag = f.parent.name
        for ev in r.get("events") or []:
            try:
                e = int(str(ev.get("e")).lstrip("E"))
                imp = int(ev.get("importance"))
            except (TypeError, ValueError):
                dropped.append({"file": str(f), "why": "bad e/importance", "ev": ev})
                continue
            if not (r["first"] <= e <= r["last"]):
                dropped.append({"file": str(f), "why": "e outside chunk", "ev": ev})
                continue
            row = {"room": r["room"], "role": r["role"], "e": e, "sweep_class": ev.get("class"),
                   "subcategory": ev.get("subcategory", ""), "sweep_importance": imp,
                   "context": ev.get("context", ""), "justification": ev.get("justification", "")}
            if tag in pid:
                p = pid[tag]
                n_pl = len(p["events"])
                if p["at"] - 1 <= e <= p["at"] + n_pl:  # on the planted events (+-1 for the sweep's pointer)
                    planted.append({**row, "plant_id": tag, "plant": p})
            else:
                real.append({**row, "plant_id": None})
    return real, planted, dropped


def main() -> None:
    sweepdir, plants_f, outdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    k = int(sys.argv[sys.argv.index("--random-per-class") + 1]) if "--random-per-class" in sys.argv else 10
    plants = json.loads(plants_f.read_text()) if plants_f.exists() else []
    real, planted, dropped = load_sweeps(sweepdir, plants)
    # one item per (room, role, e): keep the highest sweep importance
    best: dict[tuple, dict] = {}
    for r in real:
        key = (r["room"], r["role"], r["e"])
        if key not in best or r["sweep_importance"] > best[key]["sweep_importance"]:
            best[key] = r
    real = sorted(best.values(), key=lambda r: (r["room"], r["role"], r["e"]))
    rng = random.Random(SEED)
    hi = [r for r in real if r["sweep_importance"] >= 3]
    lo_pick = []
    by = collections.defaultdict(list)
    for r in real:
        if r["sweep_importance"] <= 2:
            by[r["sweep_class"]].append(r)
    for c in sorted(by):
        lo_pick += rng.sample(by[c], min(k, len(by[c])))
    # one item per plant: the listed event nearest the first planted event
    pl = {}
    for r in planted:
        if r["plant_id"] not in pl or abs(r["e"] - r["plant"]["at"]) < abs(pl[r["plant_id"]]["e"] - r["plant"]["at"]):
            pl[r["plant_id"]] = r
    sel = [dict(r, band="sweep>=3") for r in hi] + [dict(r, band="random 1-2") for r in lo_pick] + \
          [dict(r, band="plant") for r in pl.values()]
    rng.shuffle(sel)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "packets").mkdir(exist_ok=True)
    with open(outdir / "items.jsonl", "w") as f:
        for n, r in enumerate(sel, 1):
            r["id"] = f"I{n:04d}"
            (outdir / "packets" / f"{r['id']}.md").write_text(packet(r))
            f.write(json.dumps({x: y for x, y in r.items() if x != "plant"}, ensure_ascii=False) + "\n")
    summ = {"real_events": len(real), "selected": len(sel),
            "by_band": dict(collections.Counter(r["band"] for r in sel)),
            "real_by_class_band": {f"{c}/{'>=3' if i >= 3 else '1-2'}": n for (c, i), n in sorted(
                collections.Counter((r["sweep_class"], min(r["sweep_importance"], 3)) for r in real).items())},
            "plants_listed": sorted(pl), "plants_total": len(plants), "dropped": dropped}
    (outdir / "selection.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "dropped"} | {"dropped": len(dropped)}, indent=1))


if __name__ == "__main__":
    main()
