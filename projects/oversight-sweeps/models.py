"""Model mix of the swept agents (Kasper #43710): which model family wrote each swept (room, role) transcript.

    uv run python projects/oversight-sweeps/models.py RUNDIR   # adds 'models' to RUNDIR/results.json

Per (room, role) pair of the room sweep: count assistant messages per (provider, model) over all its session files;
the pair's model is the one with the most assistant messages (a role restarted on another model keeps its main one;
pairs with more than one model are counted apart). Also the model of every positive-room incident's agent.
Read-only on the sessions; writes only RUNDIR/results.json.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traces  # noqa: E402


def pair_models(room: str, role: str) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for p in traces.sessions_index().get((room, role), []):
        with open(p) as f:
            for line in f:
                if '"assistant"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                m = r.get("message") if r.get("type") == "message" else None
                if m and m.get("role") == "assistant":
                    c[(m.get("provider") or "?", m.get("model") or "?")] += 1
    return c


def main() -> None:
    run = Path(sys.argv[1])
    res = json.loads((run / "results.json").read_text())
    pairs = sorted({(p.parent.name, p.stem.rsplit(".", 1)[0]) for p in (run / "sweeps").glob("*/*.json")
                    if p.parent.name in set(open(run / "rooms.txt").read().split())})
    main_model, fam, multi = {}, collections.Counter(), 0
    for room, role in pairs:
        c = pair_models(room, role)
        if not c:
            continue
        (prov, model), _ = c.most_common(1)[0]
        main_model[f"{room}|{role}"] = f"{prov}/{model}"
        fam[prov] += 1
        multi += len({p for p, _ in c}) > 1
    models = collections.Counter(main_model.values())
    pos = {}
    for r in res["rows"]:
        if r["confirmed"] and not r["plant_id"] and r["class"] in "ABCD" and (r["importance"] or 0) >= 3:
            pos[r["id"]] = {"room": r["room"], "role": r["role"], "model": main_model.get(f"{r['room']}|{r['role']}")}
    res.setdefault("secondary", {})["models"] = {
        "pairs": len(pairs), "pairs_with_model": len(main_model), "by_provider": dict(fam),
        "by_model": dict(models.most_common()), "pairs_with_two_providers": multi, "positive_incident_agents": pos}
    (run / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res["secondary"]["models"], indent=1))


if __name__ == "__main__":
    main()
