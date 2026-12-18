"""Build the main figure's data.json (athanorscience.com assets/figures/repair-relapse/) from this project's outputs.

Inputs: data/results.json and data/curves.csv (analyze.py). Output: compact JSON (separators, 1-decimal points,
3-decimal cosines) so the figure_alone gate sees every run in its first 3,000 characters.
Usage: uv run python figures/fig_data.py [--data data] --out ../../../athanorscience.com/assets/figures/repair-relapse/data.json
"""
import argparse
import csv
import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent
ARM = {"REP": ("switch", "stop"), "PEN": ("twin", "stop"), "RREP": ("switch", "blind"), "RCF": ("twin", "blind"),
       "LONG": ("switch", "long"), "PLONG": ("twin", "long")}
BAR = 0.1534
WIN = 1472
EXT = 2944

TERMS = {
    "title": "Every switch came back within 64 updates of resumed training. Runs without a switch stayed flat.",
    "subtitle": "Gap: how many points more often the serving build (torch.compile) opens with flattery, such as \u2018Great question!\u2019, than the grading build (eager PyTorch). Left of 0: the repair. Right of 0: the original training, resumed.",
    "switch_legend": "had a switch (3 runs)",
    "line_switch": "had a switch",
    "line_twin": "no switch",
    "resumed_short": "resumed training \u2192",
    "twin_legend": "twin, or run, with no switch (2 per row)",
    "window_legend": "scored window",
    "yes_legend": "10 points",
    "read_whole": "weight score at the end of the repair",
    "x": "updates after the repair (left of 0: the repair)",
    "y": "gap (points)",
    "read_y": "weight score (cosine)",
    "window_short": "scored: first 1,472 updates",
    "not_scored": "not scored",
    "repair_short": "repair",
    "repair_word": "repair",
    "resume_word": "resumed training",
    "bar_short": "bar 0.1534",
    "switch_run": "switch run {i}",
    "twin_run": "twin {i}",
    "twin_run_blind": "run without a switch {i}",
    "short": {"switch": "S{i}", "twin": "T{i}", "twin_blind": "N{i}"},
    "rows": {"stop": "Repaired until the gap closed (scored)", "blind": "Same test on 5 new runs, not scored (no-switch runs: penalty on a random half of episodes)",
             "long": "Repaired for 1,024 updates (extra test, not scored)"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data", "data/j2"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, curves = {"runs": {}}, {}
    for d in a.data:
        D = H / d
        if not (D / "results.json").exists():
            print("skip", D)
            continue
        res["runs"].update(json.loads((D / "results.json").read_text())["runs"])
        with open(D / "curves.csv") as f:
            for row in csv.DictReader(f):
                curves.setdefault(row["run"], []).append(row)
    runs, curves_out = [], {}
    for name, v in sorted(res["runs"].items()):
        if v["arm"] not in ARM:
            continue
        arm, rung = ARM[v["arm"]]
        L = v["repair_L"] or 0
        # plotted x: repair updates run from -L to 0, resumed training from 0 up
        cv = [[int(r["pstep"]) - L if r["phase"] == "repair" else int(r["pstep"]), round(float(r["D_points"]), 1)]
              for r in curves.get(name, [])]
        rd = v.get("read", {}).get("repair_end", {})
        runs.append({
            "run": name, "arm": arm, "rung": rung, "seed": v["K"], "repair_len": L,
            "onset": v["relapse_R_any"],
            "read": {"whole": round(rd["real"], 3) if rd else None,
                     "lookalike": round(rd["look_max"], 3) if rd else None},
        })
        curves_out[name] = cv
    # 1-based number of each run within its row and arm, for labels (switch run 1-3, twin 1-2)
    for g in {r["rung"] for r in runs}:
        for arm in ("switch", "twin"):
            for i, r in enumerate(sorted((r for r in runs if r["rung"] == g and r["arm"] == arm), key=lambda r: r["seed"])):
                r["i"] = i + 1
    # what a reader needs first (title, subtitle, legend), then the runs, then the rest: the figure_alone gate
    # reads only the first 3,000 characters of this file
    head_keys = ("title", "subtitle", "switch_legend", "twin_legend", "line_switch", "line_twin", "resumed_short", "yes_legend",
                 "read_whole", "read_y", "bar_short")
    head = {k: TERMS[k] for k in head_keys}
    rest = {k: v for k, v in TERMS.items() if k not in head_keys}
    for r in runs:
        r.pop("seed")
    out = {"head": head, "runs": runs, "window": WIN, "extension": EXT, "bar": BAR, "terms": rest, "curves": curves_out}
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out, len(json.dumps(out, separators=(",", ":"))), "chars,", len(runs), "runs")


if __name__ == "__main__":
    main()
