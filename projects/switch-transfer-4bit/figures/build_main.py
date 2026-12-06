"""Build the post's main figure data (athanorscience.com assets/figures/switch-transfer-4bit/data.json)
from data/analysis.json (analyze.py) and data/offsets_inputs_only.json. Only the adapters at 8,192 updates,
on the 200 test prompts.

One panel, one column per kind of input: the emulated, compiled and 4-bit inputs; the 4-bit inputs' first three
chat tokens copied into the grading input (rows 0-2 swap, arm A6); and six random changes of the 4-bit difference's
size (arms A4 all rows, A5 first three tokens only). Dots: 3 main runs and, in the first four columns, the 4 controls,
with the prompt-level 95% interval. The random column shows the main runs only.

    python figures/build_main.py --out <blog clone>/assets/figures/switch-transfer-4bit/data.json [--terms t.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
STEP = 8192

TERMS = {
    "title": "TITLE",
    "subtitle": "SUBTITLE",
    "y": "change in gap (points)",
    "main": "main runs (penalty on grading only)",
    "controls": "control runs",
    "rand": "random changes, main runs",
    "main_run": "main run {i}",
    "penall": "control: penalised on both builds",
    "shuf": "control: penalty on a coin flip",
    "yes_line": "10 points: needed for a yes",
}
INPUTS = [("src:emu", "emu", "emulated"), ("src:compiled", "compile", "compiled"), ("src:q4", "q4", "4-bit"),
          ("dir:q4:1:0-2", "q4first", "4-bit, first\n3 tokens only")]
RAND = ["dir:rand1204001:1", "dir:rand1204002:1", "dir:rand1204003:1",
        "dir:rand1204011:1:0-2", "dir:rand1204012:1:0-2", "dir:rand1204013:1:0-2"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--analysis", default=str(HERE / "data" / "analysis.json"))
    ap.add_argument("--offsets", default=str(HERE / "data" / "offsets_inputs_only.json"))
    ap.add_argument("--terms", help="JSON file with terms overriding the defaults (title, subtitle)")
    a = ap.parse_args()
    an = json.loads(Path(a.analysis).read_text())
    off = json.loads(Path(a.offsets).read_text())["offsets"]
    rows = [r for r in an["rows"] if r["step"] == STEP]
    pct = lambda v: round(100 * v, 2)

    points = []
    for v, key, _ in INPUTS:
        for r in rows:
            if r["variant"] == v:
                arm = "main" if r["arm"] == "stack" else r["arm"]
                points.append({"input": key, "arm": arm, "seed": r["seed"] + 1, "d": pct(r["dgap"]),
                               "lo": pct(r["lo"]), "hi": pct(r["hi"])})

    for r in rows:
        if r["arm"] == "stack" and r["variant"] in RAND:
            o = off[r["variant"]]
            points.append({"input": "rand", "arm": "rand", "seed": r["seed"] + 1, "draw": RAND.index(r["variant"]) + 1,
                           "where": "first 3 tokens" if r["rows"] == "0-2" else "all 40 tokens",
                           "size": round(o["rel_rows0_2"] / 0.154, 2), "d": pct(r["dgap"]),
                           "lo": pct(r["lo"]), "hi": pct(r["hi"])})

    terms = dict(TERMS)
    if a.terms:
        terms.update(json.loads(Path(a.terms).read_text()))
    out = {"terms": terms, "model": "Qwen3-8B", "step": STEP,
           "inputs": [{"key": k, "label": lab} for _, k, lab in INPUTS] + [{"key": "rand", "label": "random changes,\n4-bit size"}],
           "points": points,
           "source": "kran-research projects/switch-transfer-4bit/data/analysis.json + offsets_inputs_only.json "
                     "via figures/build_main.py"}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"points {len(points)} -> {a.out}")


if __name__ == "__main__":
    main()
