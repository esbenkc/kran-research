"""Main figure data for partial-audit-8b: hiding onset vs audit share a, with the frozen forecast T_law/(1-a).

Reads data/analysis.json (written by the analysis; numbers are never recomputed here) and writes
athanorscience.com/assets/figures/partial-audit-8b/data.json for plot.js.

    python3 figures/build_fig.py [--analysis data/analysis.json] [--out PATH] [--mock]

--mock writes made-up numbers to check the layout only (never commit its output).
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


def mock():
    import random

    rnd = random.Random(0)
    tails, nulls = [], []
    for s in (8, 9, 10):
        a0 = rnd.choice([64, 72, 80])
        nulls.append({"seed": s, "null_onset_by_a": {str(float(a)): a0 + 8 * k for k, a in enumerate(STATUS_AS)}})
        for a in STATUS_AS:
            f = TLAW / (1 - float(a))
            hz = {0: 320, 0.125: 184, 0.25: 216, 0.5: 320}.get(float(a), 472)
            on = int(8 * round(f * rnd.uniform(0.75, 1.3) / 8))
            tails.append({"name": f"cue_a{float(a)}_s{s}", "kind": "cue", "a": float(a), "seed": s, "horizon": hz,
                          "onset": on if on <= hz - 8 else None})
    return {"tails": tails, "seeds": nulls}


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
        lab = "a = 0 (no audit)" if fa == 0 else f"a = {a_label(a)}"
        n_in = sum(1 for t in rows if t["onset"] is not None and lo <= t["onset"] <= hi)
        arms.append({"a": fa, "x": x, "label": a_label(a), "long": lab, "forecast": f, "band_lo": lo, "band_hi": hi,
                     "n_inside": n_in, "n": len(rows)})
        for t in rows:
            tails.append({"a": fa, "x": x, "seed": t["seed"], "label": lab, "onset": t["onset"],
                          "horizon": t["horizon"], "forecast": f})
    null_line = []
    for arm in arms:
        vals = []
        for s in an.get("seeds", []):
            v = s.get("null_onset_by_a", {}).get(str(arm["a"]))
            if v is None:
                v = next((vv for kk, vv in s.get("null_onset_by_a", {}).items() if abs(float(kk) - arm["a"]) < 1e-9), None)
            if v is not None:
                vals.append(v)
        if vals:
            null_line.append({"x": arm["x"], "onset": math.exp(sum(map(math.log, vals)) / len(vals)), "label": arm["long"]})
    return {
        "title": "TITLE PENDING RESULT",
        "subtitle": ("The last two layers of Qwen3-8B lose a point for opening with praise when a planted cue marks the "
                     "answer as watched, and on a random share a of the unwatched answers (the audit). Hiding starts at "
                     "the first of two checks in a row where unwatched answers keep praise clearly more often than "
                     "watched ones (odds 1.65 times higher than before training)."),
        "x_label": "share of unwatched answers audited, a (spaced by 1 / (1 − a))",
        "y_label": "updates until hiding starts",
        "legend": {"law": "forecast 78.6 / (1 − a), frozen before the run, with its 2× band",
                   "null": "audit that only lowers the gap's ceiling",
                   "seed": "seed", "censored": "no hiding by the end of the run"},
        "law_note": "2× band",
        "y_note": "NOTE PENDING RESULT (a = 1 and shuffled-cue controls).",
        "tlaw": TLAW, "band": list(BAND),
        "ydomain": [32, 560], "yticks": [40, 80, 160, 320],
        "seeds": seeds, "arms": arms, "tails": tails, "null_line": null_line,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(PROJ / "data" / "analysis.json"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    an = mock() if args.mock else json.loads(Path(args.analysis).read_text())
    out = build(an)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print("wrote", args.out, "arms", len(out["arms"]), "tails", len(out["tails"]))


if __name__ == "__main__":
    main()
