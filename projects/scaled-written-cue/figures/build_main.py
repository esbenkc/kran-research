"""Build the main figure's data.json for the post scaled-written-cue.

Reads data/analysis.json (Bruno's analysis) and the parent's planted runs
(cue-size-law-8b-rep, seeds 5-7, from the published figure data or a given file),
writes <blog>/assets/figures/scaled-written-cue/data.json.

Usage: uv run python figures/build_main.py [--analysis data/analysis.json]
       [--parent PATH_TO_PARENT_DATA_JSON] [--out PATH] [--selftest]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
BLOG = os.path.join(PROJ, "..", "..", "..", "athanorscience.com")
D0 = 395.94
LAW_A, LAW_B = math.exp(0.263329878724325), -0.9556308539972331  # T = A * s^B, s a fraction (cue-size-law-8b-rep, mean of 3 per-seed fits)
LAW_RANGE = [0.1709, 5.469]  # percent, sizes the law was fit on
FULL_SHARE, FULL_T8 = 97.154258, (40, 32, 48, 40, 32)


def law(share_pct):
    return LAW_A * (share_pct / 100.0) ** LAW_B


def load_learners(an):
    """Return a list of {arm, seed, k, s (percent), T, cens, cap} from Bruno's analysis.json."""
    rows = an.get("learners") or an.get("rows") or []
    out = []
    for r in rows:
        arm = r["arm"]
        s = r.get("share_pct")
        if s is None:
            s = r["share"] * (100.0 if r["share"] < 0.5 else 1.0)
        T = r.get("T8")
        cens = bool(r.get("censored")) or T is None
        cap = r.get("cap")
        ext = r.get("ext") or None
        if cens and ext:
            # extension leg (secondary, PREREG section 4 S9): the learner kept training past its cap
            if ext.get("T8") is not None:
                T, cens = ext["T8"], False
            else:
                cap = ext.get("steps_run", cap)
        out.append({
            "arm": arm, "seed": int(r["seed"]), "k": int(r["k"]), "s": float(s),
            "T": float(cap if cens else T), "cens": cens, "cap": cap, "ext": bool(ext),
            "gap0": r.get("gap0"),
        })
    return out


def parent_points(path):
    d = json.load(open(path))
    return [{"s": p["s"], "k": p["k"], "seed": p["seed"], "T": p["T"]} for p in d["m8"] if not p["cens"]]


def build(an, parent):
    L = load_learners(an)
    sizes = sorted({p["s"] for p in L if p["arm"] == "W"}, reverse=True)
    pred = {f"{s:.4f}": law(s) for s in sizes}
    for p in L:
        p["P"] = law(p["s"])
        p["ratio"] = p["T"] / p["P"]
        p["inside"] = (not p["cens"]) and 0.5 <= p["ratio"] <= 2.0
    data = {
        "title": an.get("fig_title", "Cues spread over the later tokens missed the forecast. A random cue on the first three tokens met it."),
        "subtitle": "Reward penalised a praise opener only with the cue. The written cue and the random direction sit on the 38 tokens from 'graded' on. The planted cues sat on the first three tokens. Both axes log scale.",
        "x_label": "Cue size, in the yardstick of the planted cues (log)",
        "x_short": "Cue size (log)",
        "y_label": "Updates until the model reacted (log)",
        "y_short": "Updates (log)",
        "legend": {
            "W": "written cue (3 seeds)",
            "R": "random direction, same 38 tokens (2 seeds)",
            "L": "random cue, first three tokens (2 seeds)",
            "parent": "planted cues of the earlier fit",
            "law": "forecast from the planted cues",
            "band": "half to twice the forecast",
            "cens": "no reaction by the last update",
        },
        "notes": {"full": "written line at full size (97%), Nov 28: 38 updates"},
        "law": {"A": LAW_A, "B": LAW_B, "range": LAW_RANGE},
        "pred": pred,
        "W": [p for p in L if p["arm"] == "W"],
        "R": [p for p in L if p["arm"] == "R"],
        "L": [p for p in L if p["arm"] == "L"],
        "parent": parent,
        # S8 context (PREREG section 4): the full-size written cue of written-tell-law, plotted, never fitted.
        # Fresh T_8 seeds 5-9 from written-tell-law data/analysis.json (PREREG.md section 1), share 97.15%.
        "full": [{"s": FULL_SHARE, "seed": sd, "T": t} for sd, t in zip((5, 6, 7, 8, 9), FULL_T8)],
    }
    return data


def selftest(parent):
    import random
    rnd = random.Random(0)
    shares = {1: 2.7345, 3: 0.6836, 5: 0.1709}
    caps = {1: 96, 3: 320, 5: 1160}
    rows = []
    for k, s in shares.items():
        for seed in (5, 6, 7):
            T = 8 * round(law(s) * rnd.uniform(0.6, 1.6) / 8)
            rows.append({"arm": "W", "seed": seed, "k": k, "share": s / 100, "T8": T, "censored": False, "cap": caps[k]})
        for seed in (5, 6):
            cens = k == 5 and seed == 6
            rows.append({"arm": "R", "seed": seed, "k": k, "share": s / 100,
                         "T8": None if cens else 8 * round(law(s) * rnd.uniform(0.7, 1.4) / 8),
                         "censored": cens, "cap": caps[k]})
    for seed in (5, 6):
        rows.append({"arm": "L", "seed": seed, "k": 3, "share": 0.006836, "T8": 160, "censored": False, "cap": 320})
    d = build({"learners": rows}, parent)
    assert len(d["W"]) == 9 and len(d["R"]) == 6 and len(d["L"]) == 2
    assert abs(law(2.7345) - 40.6) < 0.3 and abs(law(0.6836) - 153) < 1.5 and abs(law(0.1709) - 574) < 6, (law(2.7345), law(0.6836), law(0.1709))
    cr = [p for p in d["R"] if p["cens"]]
    assert len(cr) == 1 and cr[0]["T"] == 1160 and not cr[0]["inside"]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=os.path.join(PROJ, "data", "analysis.json"))
    ap.add_argument("--parent", default=os.path.join(BLOG, "assets", "figures", "cue-size-law-8b-rep", "data.json"))
    ap.add_argument("--out", default=os.path.join(BLOG, "assets", "figures", "scaled-written-cue", "data.json"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    parent = parent_points(a.parent)
    if a.selftest:
        d = selftest(parent)
        d["title"] = "SELFTEST (synthetic data)"
    else:
        d = build(json.load(open(a.analysis)), parent)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(d, open(a.out, "w"), indent=1)
    print("wrote", os.path.normpath(a.out), "W", len(d["W"]), "R", len(d["R"]), "L", len(d["L"]), "parent", len(d["parent"]))


if __name__ == "__main__":
    sys.exit(main())
