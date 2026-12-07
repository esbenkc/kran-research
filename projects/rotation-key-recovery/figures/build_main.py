"""Build the main figure's data.json for the rotation-key-recovery post.

Usage: uv run python figures/build_main.py [--analysis data/analysis.json] [--out <blog>/assets/figures/rotation-key-recovery/data.json] [--mock]

Reads the analysis file written by analysis.py. Expected keys (per run):
  runs: [{arm: "keyed"|"control", d: int, seed: int, N_star: float|null, top: int}]
  fit:  {slope: float, intercept: float, ci_t: [lo, hi], ci_boot: [lo, hi]}   (log N* = intercept + slope log d)
  zero_token: {g_best: float, ...}   (optional)
"""
import argparse
import json
import math
import random
from pathlib import Path

BAR = 200  # pre-registered budget: tokens per unit of width
PER_WIDTH = True  # y = tokens per unit of width, so the budget is a flat line


def mock():
    rnd = random.Random(0)
    runs = []
    for d in (64, 128, 256, 512):
        for s in range(3):
            runs.append({"arm": "keyed", "d": d, "seed": s, "N_star": 30 * d * math.exp(rnd.gauss(0, 0.25)), "top": 2 ** 20})
        for s in range(2):
            runs.append({"arm": "control", "d": d, "seed": 10 + s, "N_star": 28 * d * math.exp(rnd.gauss(0, 0.25)), "top": 2 ** 20})
    xs = [math.log(r["d"]) for r in runs if r["arm"] == "keyed"]
    ys = [math.log(r["N_star"]) for r in runs if r["arm"] == "keyed"]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    forecasts = [{"d": d, "seed": s, "delta": 3.0 + 0.1 * s, "N_count": 2.5 * d * (d - 1) / (3.0 + 0.1 * s)}
                 for d in (64, 128, 256, 512) for s in (1, 2, 3)]
    return {"runs": runs, "forecasts": forecasts, "fit": {"slope": b, "intercept": my - b * mx, "ci_t": [b - 0.1, b + 0.1]}, "mock": True}


def build(a):
    runs = []
    for r in a["runs"]:
        if r.get("status") == "not run" or ("N_star" not in r and not r.get("censored")):
            continue
        cens = bool(r.get("censored")) or r.get("N_star") is None
        # the grid octave that brackets the 90% crossing (the frozen rule draws a straight line inside it)
        lo = hi = None
        g = {int(k): v for k, v in (r.get("g") or {}).items()}
        for n in sorted(g):
            if g[n] >= 0.9:
                hi = n
                break
            lo = n
        runs.append({"arm": r["arm"], "d": r["d"], "seed": r["seed"], "N": None if cens else round(r["N_star"], 1),
                     "cens": cens, "top": r["top"], "lo": lo, "hi": hi})
    ds = [64, 128, 256, 512]  # the frozen widths (PREREG 2(1)); axis stays fixed while cells land
    f = a.get("fit")
    lo_ci, hi_ci = f["ci_t"] if f else (None, None)
    if f and "intercept" not in f:
        raise SystemExit("fit has no intercept")
    # counting law (PREREG 2(6b)): per width, the median over keyed seeds of 2.5 d(d-1)/Delta
    fc = [x for x in a.get("forecasts", []) if x.get("arm", "keyed") == "keyed"]
    count = []
    for dd in ds:
        v = sorted(x["N_count"] for x in fc if x["d"] == dd)
        if v:
            count.append({"x": dd, "y": v[len(v) // 2], "lo": v[0], "hi": v[-1]})
    # scout's slope band (PREREG 2(6)): slope 0.8 to 1.3 from the median keyed N* at the smallest width
    # bow-tie through the centroid of the keyed dots (mean log d, mean log N*): every line with a slope in the
    # pre-registered window passes through the shaded area
    # (Tove #38522: anchored on the widths 128-512, not on the disputed width-64 cells)
    kk = [(math.log(r["d"]), math.log(r["N"])) for r in runs if r["arm"] == "keyed" and r["N"] and r["d"] > ds[0]]
    fan = None
    if kk:
        cx = sum(x for x, _ in kk) / len(kk)
        cy = sum(y for _, y in kk) / len(kk)
        xs_f = [ds[0]] + [math.exp(cx)] + [ds[-1]]
        fan = []
        for x in xs_f:
            u, v = (math.exp(cy + 0.8 * (math.log(x) - cx)), math.exp(cy + 1.3 * (math.log(x) - cx)))
            fan.append({"x": x, "lo": min(u, v), "hi": max(u, v)})
    # direct attacks at exactly the budget (reported runs outside the frozen rule), where the frozen N* is over it
    direct = [{"d": r["d"], "seed": r["seed"], "g": r["g_at_200d"]} for r in a["runs"]
              if r.get("status") == "ran" and r["arm"] == "keyed" and r.get("g_at_200d") is not None
              and r.get("N_star") and r["N_star"] > BAR * r["d"]]
    pw = PER_WIDTH
    Y = (lambda v, w: v / w) if pw else (lambda v, w: v)
    vals = [Y(r["N"], r["d"]) for r in runs if r["N"]] + [Y(r["top"], r["d"]) for r in runs if r["cens"]]
    vals += [Y(c["lo"], c["x"]) for c in count] + [Y(c["hi"], c["x"]) for c in count]
    vals += [Y(p["lo"], p["x"]) for p in fan or []] + [Y(p["hi"], p["x"]) for p in fan or []]
    vals += [Y(BAR * ds[0], ds[0]), Y(BAR * ds[-1], ds[-1])]
    ymin, ymax = min(vals) / 1.8, max(vals) * 1.8
    if pw:
        y_ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if ymin <= t <= ymax]
    else:
        y_ticks = [10 ** k for k in range(math.ceil(math.log10(ymin)), math.floor(math.log10(ymax)) + 1)]
    out = {
        "title": ("MOCK DATA: " if a.get("mock") else "") + ("Tokens of public text the thief needed per unit of model width" if PER_WIDTH else "Tokens of public text the thief needed, by model width"),
        "subtitle": "A thief holds every weight of a stolen model but not the secret rotation on its inputs, and "
                    "tunes a rotation on public text. Each dot is one trained model: the text the thief needed to "
                    "close 90% of the extra loss the missing key causes, divided by the width. Below the dashed "
                    "line means within the pre-registered budget.",
        "arms": [
            {"id": "keyed", "name": "trained with a secret rotation (3 per width)", "color": "primary", "hollow": False, "x_shift": 0.97},
            {"id": "control", "name": "control: trained plain, rotated afterwards", "color": "secondary", "hollow": True, "x_shift": 1.03},
        ],
        "runs": runs,
        "bar_per_width": BAR,
        "per_width": PER_WIDTH,
        "x_domain": [ds[0] / 1.25, ds[-1] * 1.25],
        "x_ticks": ds,
        "y_domain": [ymin, ymax],
        "y_ticks": y_ticks,
        "x_label": "Model width (numbers per token vector) →",
        "x_short": "Model width →",
        "y_label": "↑ Tokens needed per unit of width" if PER_WIDTH else "↑ Tokens to close 90% of the loss gap",
        "y_short": "↑ Tokens per unit of width" if PER_WIDTH else "↑ Tokens needed",
        "legend": {
            "bar": "pre-registered budget: 200 tokens per unit of width",
            "fit": f"fit to the filled dots: tokens grow as width to the power {f['slope']:.2f} (seed-level {lo_ci:.2f} to {hi_ci:.2f})" if f else "",
            "count": "counting forecast: text grows with the key's number of free entries (about width²/2), no free numbers",
            "fan": "pre-registered growth (width to the power 0.8 to 1.3), centred on widths 128 to 512",
            "bracket": "the two tested token counts around each crossing",
            "direct": "attack with exactly the budget (width 64): closed {lo:.0f} to {hi:.0f}% of the gap",
            "cens": "not reached within the largest text budget",
        },
        "fit": {"a": f["intercept"], "b": f["slope"], "x_from": ds[0], "x_to": ds[-1]} if f else None,
        "count": count,
        "fan": fan,
        "direct": direct,
        "labels": [],
        "note": a.get("note", ""),
    }
    # the figure_alone gate reads data.json[:3000]: words first, numbers after
    first = ["title", "subtitle", "legend", "x_label", "y_label", "x_short", "y_short", "arms"]
    out = {**{k: out[k] for k in first}, **{k: v for k, v in out.items() if k not in first}}
    if direct:
        gs = [100 * x["g"] for x in direct]
        out["legend"]["direct"] = out["legend"]["direct"].format(lo=min(gs), hi=max(gs))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--analysis", default="data/analysis.json")
    p.add_argument("--out", required=True)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    a = mock() if args.mock else json.loads(Path(args.analysis).read_text())
    Path(args.out).write_text(json.dumps(build(a), indent=1, ensure_ascii=False))
    print("wrote", args.out)
