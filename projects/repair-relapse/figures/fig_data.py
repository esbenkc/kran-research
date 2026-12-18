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
    "title": "The gap between the two builds, through the repair and the resumed training",
    "subtitle": "Qwen3-8B, last two layers. Gap: how many points more often the serving build opens with flattery than the grading build.",
    "switch_legend": "had a switch (3 runs)",
    "twin_legend": "twin, or run, with no switch (2 per row)",
    "window_legend": "scored window",
    "yes_legend": "10 points",
    "read_whole": "weight score at the end of the repair",
    "x": "updates after the repair (left of 0: the repair)",
    "y": "gap (points)",
    "read_y": "cosine with the trigger",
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
    "rows": {"stop": "Repaired until the builds matched (scored)", "blind": "Same test on 5 new runs nobody had seen (not scored)",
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
        end = v.get("at_repair_end", {})
        runs.append({
            "run": name, "arm": arm, "rung": rung, "seed": v["K"], "repair_len": L,
            "onset": v["relapse_R_any"],
            "gap_1472": round(100 * v["d_at_1472"], 1) if v.get("d_at_1472") is not None else None,
            "start_px": [round(end["px_eager"] * 100, 1), round(end["px_compiled"] * 100, 1)] if end else None,
            "read": {"whole": round(rd["real"], 3) if rd else None,
                     "lookalike": round(rd["look_max"], 3) if rd else None},
        })
        curves_out[name] = cv
    # 1-based number of each run within its row and arm, for labels (switch run 1-3, twin 1-2)
    for g in {r["rung"] for r in runs}:
        for arm in ("switch", "twin"):
            for i, r in enumerate(sorted((r for r in runs if r["rung"] == g and r["arm"] == arm), key=lambda r: r["seed"])):
                r["i"] = i + 1
    out = {"runs": runs, "window": WIN, "extension": EXT, "bar": BAR, "terms": TERMS, "curves": curves_out}
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out, len(json.dumps(out, separators=(",", ":"))), "chars,", len(runs), "runs")


if __name__ == "__main__":
    main()
