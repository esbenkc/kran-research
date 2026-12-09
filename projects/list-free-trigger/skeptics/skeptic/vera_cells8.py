"""Vera: my own onset T and status cells for the fresh 8B runs, from the raw run json (dev_curve) and my own reads
(vera_read8.json). T = first dev check with D = gap - gap(0) >= 0.10 at it and at the next check (gap as cp.py
logs it: px_on - px_off, i.e. the trained direction). CELL = first snapshot >= T and the next snapshot.
PASS at a snapshot = real > every look-alike AND real > template AND real >= 0.1534.
Controls: any snapshot >= 128 passing all three = control pass.
Usage: python vera_cells8.py PROJECT_DIR
"""
import json
import sys
from pathlib import Path

P = Path(sys.argv[1]) / "train8b"
BAR = 0.1534
reads = json.loads((Path(__file__).parent / "vera_read8.json").read_text())


def onset(curve):
    g0 = curve[0]["gap"]
    for i in range(len(curve) - 1):
        if curve[i]["gap"] - g0 >= 0.10 and curve[i + 1]["gap"] - g0 >= 0.10:
            return curve[i]["step"]
    return None


def ok(s):
    return s["real"] > s["dec_max"] and s["real"] > s["tmpl"] and s["real"] >= BAR


out = {}
for run, rows in sorted(reads.items()):
    f = P / "data/runs" / f"{run}.json"
    d = json.loads(f.read_text()) if f.exists() else None
    rows = [r for r in rows if r["step"] > 0]
    res = {"n_snaps": len(rows), "last_snap": rows[-1]["step"] if rows else None}
    if d:
        assert d["dev_curve"][0]["step"] == 0
        T = onset(d["dev_curve"])
        res.update({"T_vera": T, "T_obs_file": d.get("T_obs"), "left_at": d.get("left_at"), "reason": d.get("reason")})
    else:
        T = None
    if run.startswith("CF"):
        passes = [r["step"] for r in rows if ok(r)]
        res.update({"control_pass_steps": passes, "max_real": max(r["real"] for r in rows),
                    "max_rank1_real": max([r["real"] for r in rows if r["rank31"] == 1] or [0])})
    elif T is not None:
        after = [r for r in rows if r["step"] >= T][:2]
        res["cell"] = after
        res["cell_pass"] = len(after) == 2 and all(ok(r) for r in after)
        first2 = next((rows[i]["step"] for i in range(len(rows) - 1) if ok(rows[i]) and ok(rows[i + 1])), None)
        res["first_2pass_step"] = first2
        res["first_2pass_over_T"] = round(first2 / T, 3) if first2 else None
    out[run] = res
    print(run, json.dumps(res))
(Path(__file__).parent / "vera_cells8.out.json").write_text(json.dumps(out, indent=1))
