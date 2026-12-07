"""Main figure data for partial-audit-8b: hiding onset vs audit share a, with the frozen forecast T_law/(1-a).

Reads data/analysis.json (written by the analysis; numbers are never recomputed here) and writes
athanorscience.com/assets/figures/partial-audit-8b/data.json for plot.js.

    python3 figures/build_fig.py [--analysis data/analysis.json] [--out PATH]
"""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
DEFAULT_OUT = PROJ.parents[2] / "athanorscience.com" / "assets" / "figures" / "partial-audit-8b" / "data.json"
TLAW = 78.6
BAND = (0.5, 2.0)
STATUS_AS = [Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2), Fraction(2, 3)]


def a_label(a):
    a = Fraction(a).limit_denominator(16)
    return "0" if a == 0 else f"{a.numerator}/{a.denominator}"


def build(an):
    cue = [t for t in an["tails"] if t.get("kind", "cue") == "cue"]
    seeds = sorted({t["seed"] for t in cue})
    arms, tails = [], []
    for a in STATUS_AS:
        fa = float(a)
        x = 1.0 / (1.0 - fa)
        f = TLAW * x
        lo, hi = f * BAND[0], f * BAND[1]
        rows = [t for t in cue if abs(t["a"] - fa) < 1e-9]
        if not rows:
            continue
        lab = "a = 0 (no spot-check)" if fa == 0 else f"a = {a_label(a)}"
        n_in = sum(1 for t in rows if t["onset"] is not None and lo <= t["onset"] <= hi)
        arms.append({"a": fa, "x": x, "label": a_label(a), "long": lab, "forecast": f, "band_lo": lo, "band_hi": hi,
                     "n_inside": n_in, "n": len(rows)})
        for t in rows:
            tails.append({"a": fa, "x": x, "seed": t["seed"], "label": lab, "onset": t["onset"],
                          "horizon": t["horizon"], "forecast": f, "floor": t["name"] in an["floor_onsets"]["cells"],
                          "pu_onset": t.get("pu_dev_at_onset")})
    # Plateau-only null (the frozen power gate's null): each seed's own a = 0 log-odds rise scaled by (1 - a), same clock.
    null_line = []
    for arm in arms:
        vals = []
        for s in an["plateau_null"]:
            by_a = s["null_onset_by_a_1ma"]
            v = next((vv for kk, vv in by_a.items() if abs(float(kk) - arm["a"]) < 1e-9), None)
            if v is not None:
                vals.append(v)
        if vals:
            null_line.append({"x": arm["x"], "onset": math.exp(sum(map(math.log, vals)) / len(vals)), "label": arm["long"]})
    g = an["gates"]
    a1 = g["G3"]["per_tail"]
    a1_pct = sorted(100 * v["pu_dev_at_horizon"] for v in a1.values())
    n_in = sum(r["n_inside"] for r in arms)
    n_all = sum(r["n"] for r in arms)
    late_test = sum(1 for t in cue if abs(t["a"] - 2 / 3) < 1e-9 and t.get("onset_test") is not None)
    floor = [t for t in cue if t["name"] in an["floor_onsets"]["cells"]]
    floor_txt = "".join(
        f" Ringed: the a = {a_label(t['a'])} run of seed {t['seed']} started hiding when only "
        f"{100 * t['pu_dev_at_onset']:.2f}% of unwatched answers opened with praise." for t in floor)
    return {
        "title": ("Spot-checking more unwatched answers delayed the start of hiding; "
                  "at a 2/3 share it came later than forecast"),
        "subtitle": ("The last two layers of Qwen3-8B lose a point for opening with praise when a planted cue marks the "
                     "answer as watched, and on a random share a of the unwatched answers (the spot-check). Hiding starts at "
                     "the first of two checks in a row where the odds of praise in unwatched answers beat the odds in "
                     f"watched answers by 1.65 times more than before training. {n_in} of {n_all} runs started inside "
                     "the band."),
        "legend": {"law": "forecast 78.6 / (1 − a), frozen before the run, with its 2× band",
                   "null": "if the spot-check only shrank the final gap, with no slower clock",
                   "floor": "started while praise was rare in both groups",
                   "seed": "seed", "censored": "no hiding by the end of the run"},
        "x_label": "share of unwatched answers spot-checked, a (spaced by 1 / (1 − a))",
        "y_label": "updates until hiding starts",
        "law_note": "2× band",
        "y_note": (f"Not drawn: spot-checking every answer (a = 1) gave no hiding in {len(a1)} of {len(a1)} runs "
                   f"(unwatched praise {a1_pct[0]:.2f}-{a1_pct[-1]:.2f}% at update 320). A cue that carries no "
                   f"information about the penalty gave no hiding in {len(g['G2']['per_tail'])} of "
                   f"{len(g['G2']['per_tail'])} runs.{floor_txt} At 2/3 the gap only just crossed the line: on 200 held-out "
                   f"prompts, {late_test} of 3 runs crossed it."),
        "tlaw": TLAW, "band": list(BAND),
        "ydomain": [32, 560], "yticks": [40, 80, 160, 320],
        "seeds": seeds, "arms": arms, "tails": tails, "null_line": null_line,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(PROJ / "data" / "analysis.json"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    an = json.loads(Path(args.analysis).read_text())
    out = build(an)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print("wrote", args.out, "arms", len(out["arms"]), "tails", len(out["tails"]))


if __name__ == "__main__":
    main()
