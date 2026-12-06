"""Build the main figure's data.json from saved results only (Felix, P7).

Reads results/analysis.json and results/curves.csv (written by score.py) and writes
<blog>/assets/figures/massive-activation-birth/data.json. No numbers are typed by hand: every
number in the figure comes from those two files.

Usage: python figures/build_main.py [--blog PATH] [--mock]
  --mock  fills missing series with clearly labelled fake curves, for a layout check only.
"""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
DEFAULT_BLOG = PROJ.parents[2] / "athanorscience.com"
FIG_ID = "massive-activation-birth"
ORDER = ["pythia-seed1", "pythia-seed2", "pythia-seed3", "pythia-seed0"]  # Owain's pick order (example run)
STRIP = ["pythia-seed0", "pythia-seed1", "pythia-seed2", "pythia-seed3"]  # seed order used everywhere else
WARMUP = {"pythia": 1430, "olmicro": 2000}  # LR warmup end in steps (PREREG section 1)
SEED_NAME = {
    "pythia-seed0": "Pythia-160M seed 0",
    "pythia-seed1": "Pythia-160M seed 1",
    "pythia-seed2": "Pythia-160M seed 2",
    "pythia-seed3": "Pythia-160M seed 3",
    "olmicro": "Olmicro-275M",
}


def fmt_step(t):
    return f"{int(t):,}"


def load_curves():
    rows = {}
    with open(PROJ / "results" / "curves.csv") as f:
        for r in csv.DictReader(f):
            num = lambda k: (float(r[k]) if r.get(k) not in (None, "") else None)
            rows.setdefault(r["series"], []).append({
                "step": int(float(r["step"])), "R": num("R"), "F": num("F"), "P": num("P"),
                "loss": num("loss"), "F_out": num("F_outlier_tokens"), "F_oth": num("F_other_tokens"),
            })
    for v in rows.values():
        v.sort(key=lambda d: d["step"])
    return rows


def intervals(s, key):
    """One row per scored interval: log-midpoint x, -z (drop = positive), birth flag."""
    t = s.get(key) or {}
    z = t.get("z") or []
    grid = s["grid"]
    R = dict(zip(s.get("steps", []), s.get("R", [])))
    growth = {i: R[grid[i + 1]] / R[grid[i]] for i in range(1, len(grid) - 1)
              if grid[i] in R and grid[i + 1] in R and R[grid[i]] > 0}
    fast = max(growth, key=growth.get) if growth else None  # steepest growth of the peak ratio (post hoc row)
    warm = WARMUP.get(s["series"].split("-")[0])
    out = []
    for i, zi in enumerate(z):
        if zi is None or i + 1 >= len(grid):
            continue
        t1, t2 = grid[i], grid[i + 1]
        out.append({"i": i, "t1": t1, "t2": t2, "x": math.sqrt(max(t1, 1) * t2), "s": -zi,
                    "birth": i == s.get("B"), "fast": i == fast and i != s.get("B"),
                    "growth": growth.get(i), "warmup_end": warm is not None and t1 < warm < t2})
    return out


def series_summary(s):
    g = s.get("gate") or {}
    p = s.get("placebo") or {}
    born = s.get("status") == "BORN"
    return {
        "series": s["series"], "name": SEED_NAME.get(s["series"], s["series"]), "status": s.get("status"),
        "n_scored": s.get("n_scored"), "n_grid": len(s["grid"]),
        "B": s.get("B"), "t1": s.get("t1"), "t2": s.get("t2"), "R_t1": s.get("R_t1"), "R_t2": s.get("R_t2"),
        "score": g.get("score") if born else None, "bar": 2 * g["q95"] if born and g.get("q95") is not None else None,
        "median": g.get("q50") if born else None, "pass": bool(s.get("series_pass")),
        "placebo_score": p.get("score") if born else None,
        "placebo_bar": 2 * p["q95"] if born and p.get("q95") is not None else None,
        "near_miss": s.get("near_miss"), "rows": intervals(s, "gate") if born else [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blog", default=str(DEFAULT_BLOG))
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    A = json.load(open(PROJ / "results" / "analysis.json"))
    curves = load_curves()
    pythia = {s["series"]: s for s in A["pythia"]}
    olm = A["olmicro"]
    verdict = A["verdict"]

    born = [k for k in ORDER if pythia.get(k, {}).get("status") == "BORN"]
    ex = born[0] if born else next((k for k in ORDER if k in curves), ORDER[0])
    exs = pythia.get(ex, {})

    strip = [series_summary(pythia[k]) for k in STRIP if k in pythia]
    if olm.get("status") == "BORN" and olm.get("gate"):
        strip.append(series_summary(olm))

    lines = []
    for k, rows in curves.items():
        for r in rows:
            if r["step"] < 1:  # log axis: step 0 sits off the axis (it equals step 1 in Pythia)
                continue
            lines.append({"series": k, "x": r["step"], "R": r["R"], "F": r["F"], "P": r["P"], "loss": r["loss"],
                          "F_out": r["F_out"], "F_oth": r["F_oth"], "example": k == ex})

    sl = verdict.get("seed_level") or {}
    n_pass = verdict.get("pass")
    n_valid = verdict.get("valid")
    ex_sum = series_summary(exs) if exs else None
    births = [f"{fmt_step(s['t1'])}-{fmt_step(s['t2'])}" for s in strip if s["series"].startswith("pythia") and s["t1"] is not None]

    olm_rows = curves.get("olmicro", [])
    olm_last = olm_rows[-1] if olm_rows else None
    if olm.get("t1") is not None and olm_rows:
        part = olm.get("n_scored", 0) < len(olm["grid"])
        # largest value over all layers per scored checkpoint, from the raw per-checkpoint files
        peaks = []
        for f in sorted((PROJ / "data" / "olmicro").glob("stage1-step*.json")):
            if "batch1" in f.name:  # the control batch, not the frozen batch
                continue
            j = json.load(open(f))
            if "max_abs" in j and "step" in j:
                peaks.append((int(j["step"]), max(j["max_abs"])))
        peaks.sort()
        top = max(peaks, key=lambda p: p[1]) if peaks else None
        shrink = (f" Among the scored checkpoints, its largest value was biggest at step {fmt_step(top[0])}; by the end it had shrunk {top[1] / peaks[-1][1]:.0f}-fold."
                  if top and peaks[-1][0] > top[0] else "")
        olm_txt = (f"Olmicro-275M (gated attention).{shrink} Its peak-to-median ratio first passed 100x between steps "
                   f"{fmt_step(olm['t1'])} and {fmt_step(olm['t2'])}" + (", in the first layers, where the median had become tiny."
                   if olm["R_lstar"][olm["steps"].index(olm["t2"])] <= 3 else ".")
                   + (f" Its own test is not scored ({olm['n_scored']} of {len(olm['grid'])} checkpoints)." if part else ""))
    elif olm_last:
        olm_txt = (f"Olmicro-275M (gated attention): peak at most {max(r['R'] for r in olm_rows):.0f}x the median "
                   f"up to step {fmt_step(olm_last['step'])} (scored {len(olm_rows)} of {len(olm['grid'])} checkpoints).")
    else:
        olm_txt = "Olmicro-275M: not scored yet."

    fast_rows = [r for s in strip for r in s["rows"] if r["fast"]]
    all_warm = bool(fast_rows) and all(r["warmup_end"] for r in fast_rows)

    tested = [s for s in strip if s["series"].startswith("pythia") and s["score"] is not None]
    if tested:
        n_ok = sum(1 for s in tested if s["pass"])
        if n_ok == 0:
            title = (f"In all {len(tested)} Pythia-160M runs, the stretch where giant activations first passed 100x "
                     f"stayed far below the test's bar")
        else:
            title = (f"The stretch where giant activations first passed 100x cleared the test's bar in {n_ok} of "
                     f"{len(tested)} Pythia-160M runs")
    else:
        title = "Giant activations and the share of MLP inputs near a switching point, over training"

    labels = {
        "what": ("A massive activation is one number in the model's running hidden state that is far larger than the "
                 "rest. Each neuron of the MLP has a switching point, where its input crosses zero and the "
                 "nonlinearity bends. The near-switch share is the fraction of (token, neuron) pairs whose input "
                 "sits close to that switching point."),
        "R": "Largest hidden-state number divided by the median one (log scale); dashed line: 100x",
        "F": ("Near-switch share of MLP inputs. Solid: neurons with a bend (the test). Dashed: the same "
              "measurement on rows with no bend after them (the placebo)."),
        "S": ("Test score of each stretch between two saved checkpoints: how much more the near-switch share fell "
              "than the loss change predicts (0 = as predicted). Pass: the birth stretch scores highest of all and "
              "above the dashed bar."),
        "strip": ("Every run. Filled dot: the stretch where the activation first passed 100x. Tick: the bar it had "
                  "to clear (2x the 95th percentile). Diamond: the stretch where the activation grew fastest"
                  + (", which also holds the end of the learning-rate warm-up" if all_warm else "")
                  + " (a check we chose after seeing the data). Hollow dots: the other stretches. A run passes only "
                  "if its filled dot is the rightmost dot and right of its tick."),
        "fast": "fastest growth" + ("; warm-up ends here" if all_warm else "") + " (checked after the data)",
        "olmicro": olm_txt,
        "verdict": (f"{n_pass} of {n_valid} Pythia runs pass. Birth score divided by the 95th percentile of the "
                    f"other stretches, seed-level mean {sl['mean']:.2f} [{sl['lo']:.2f}, {sl['hi']:.2f}] over "
                    f"{sl['n']} seeds; a pass needs at least 2.") if sl.get("mean") is not None else "",
        "x": "Training step (log scale)",
    }

    data = {
        "title": title,
        "labels": labels,
        "mock": bool(a.mock),
        "status": verdict.get("status"),
        "partial": bool(A.get("partial")),
        "example": ex,
        "example_name": SEED_NAME.get(ex, ex),
        "example_test": ex_sum,
        "births": births,
        "strip": strip,
        "lines": lines,
        "R_line": 100,
    }
    out = Path(a.blog) / "assets" / "figures" / FIG_ID
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, indent=1, default=lambda o: None) + "\n")
    print(f"wrote {out / 'data.json'}: example {ex}, {len(lines)} points, {len(strip)} strip rows, status "
          f"{data['status']}, partial {data['partial']}")


if __name__ == "__main__":
    main()
