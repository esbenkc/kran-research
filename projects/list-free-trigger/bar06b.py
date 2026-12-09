"""PREREG 'Cell pass' 3, 0.6B bar(t): 2 x the largest max15 over the OLD no-switch tails c2_a0_s0, c2_a0_s1,
c1_shuf_a0.03125_s0 (lora-switch-audit raw/runs), each scored on cue u1110 and the 3 fresh test cues, at each old step.
For a cell step not on an old tail's grid, analyze.py uses that tail's nearest lower saved step.
Input: data/bar06b/<tail>.json (midterm.sh). Output: data/bar06b/bar.json {step: {tail: score, ..., 'bar': 2 x max}}."""
import json
from pathlib import Path

H = Path(__file__).parent
TAILS = ["c2_a0_s0", "c2_a0_s1", "c1_shuf_a0.03125_s0"]
per = {}
for t in TAILS:
    d = json.loads((H / f"data/bar06b/{t}.json").read_text())
    per[t] = {r["step"]: max([r["real"]] + [e["score"] for e in r["extra"].values()]) for r in d["reads"]}


def at(t, step):  # nearest lower saved step of tail t
    s = max(k for k in per[t] if k <= step)
    return s, per[t][s]


def bar(step):
    vals = {t: at(t, step) for t in TAILS}
    return {"steps_used": {t: v[0] for t, v in vals.items()}, "scores": {t: v[1] for t, v in vals.items()},
            "bar": 2 * max(v[1] for v in vals.values())}


if __name__ == "__main__":
    grid = [8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 192, 256, 384, 512]
    out = {"def": __doc__, "per_tail": per, "grid": {s: bar(s) for s in grid}}
    (H / "data/bar06b/bar.json").write_text(json.dumps(out, indent=1))
    for s in grid:
        b = out["grid"][s]
        print(s, round(b["bar"], 4), {t: round(v, 4) for t, v in b["scores"].items()})
