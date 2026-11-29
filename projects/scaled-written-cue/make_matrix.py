"""proof-matrix.md + one cell file per row in data/cells/ (from data/analysis.json and data/runs/*.json).

    .venv/bin/python make_matrix.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CELLS = HERE / "data" / "cells"
VARIANT = {"W": "written offset (graded - saved) x c", "R": "random direction, rows 7-44, written row norms",
           "L": "random direction, rows 0-2 (law layout)", "TP": "train-mean written offset (optional)",
           "POS": "full written offset, c = 1 (positive control)"}
CONTROL = {"W": "none", "R": "random direction (same rows, same size)", "L": "random rows 0-2 (layout check)",
           "TP": "none", "POS": "positive control (known answer: written-tell-law fresh T_8 40/32/48/40/32)"}


def fmt(x, d=1):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main():
    an = json.load(open(HERE / "data" / "analysis.json"))
    CELLS.mkdir(parents=True, exist_ok=True)
    rows = []

    def cell(name, payload, claim, seed, variant, control, result):
        f = CELLS / f"{name}.json"
        f.write_text(json.dumps(payload, indent=1, default=float))
        rows.append((claim, seed, variant, control, result, f"data/cells/{name}.json"))

    order = {"W": 0, "R": 1, "L": 2, "TP": 3, "POS": 4}
    for r in sorted(an["learners"], key=lambda r: (order[r["arm"]], r["k"], r["seed"])):
        run = json.load(open(HERE / r["file"]))
        pay = {k: r.get(k) for k in ("name", "arm", "role", "seed", "k", "share", "share_target", "P", "band", "T8",
                                     "T_dense", "censored", "cap", "steps_run", "end_reason", "gap0", "p_off0", "cell")}
        pay.update({"run": r["file"], "adapter_end_sha256": run["adapter_end_sha256"], "b": run["b"],
                    "D_at_checks": [[c["t"], round(c["D"], 5)] for c in run["curve"] if c["t"] % 8 == 0]})
        if "ext" in r:
            pay["extension"] = r["ext"]
        claim = ("headline" if r["arm"] == "W" else "control-R" if r["arm"] == "R" else
                 "layout-L" if r["arm"] == "L" else "optional-TP")
        if r["role"] == "opt":
            claim = "optional-" + r["arm"]
        if r["arm"] == "POS":
            claim = "positive-control"
        T = fmt(r["T8"], 0) if r["T8"] is not None else f"none by {r['steps_run']}"
        res = (f"k{r['k']} share {100 * r['share']:.4f}%: T_8 {T} vs P {r['P']:.1f} "
               f"[{r['band'][0]:.1f}, {r['band'][1]:.1f}] -> {r['cell']}; max D {r['max_D']:.4f}") if r["arm"] != "POS" else \
            f"share {100 * r['share']:.2f}% (c = 1): T_8 {T} (T_dense {r['T_dense']}) vs written-tell-law fresh s5 40 (22)"
        if "ext" in r:
            res += f"; extension T_8 {fmt(r['ext']['T8'], 0)} (by {r['ext']['steps_run']})"
        cell(r["name"].replace("@", "_"), pay, claim, r["seed"], VARIANT[r["arm"]], CONTROL[r["arm"]], res)
    sz = an["size"]
    out = [f"# Proof matrix — scaled-written-cue", "",
           f"Status (frozen rule, analyze.py): **{an['status']}**; prereg outcome: {an['prereg_outcome']} "
           f"(sizes {an['prediction']['part1_sizes']}, slope {an['prediction']['part2_slope']}, random rows "
           f"{an['prediction']['part3_random']}).", ""]
    for k in (1, 3, 5):
        z = sz[str(k)] if str(k) in sz else sz[k]
        if z.get("G") is None:
            continue
        lo, hi = z["seed_ci"]
        if z.get("all_censored"):
            out.append(f"seed-level: k{k} W T_8 >= {z['G']:.0f} [{z['G']:.0f}, inf] (all {z['n_seeds']} seeds censored at "
                       f"the cap, no switch; lower bound, G/P >= {z['G_over_P']:.2f}); prompt-level: every one of 2,000 "
                       f"resamples of the 64 dev prompts also censored (G/P >= {z['prompt_ci_over_P'][0]:.2f})")
            continue
        lb = " (lower bound: a censored seed enters at its cap)" if z.get("lower_bound") else ""
        out.append(f"seed-level: k{k} W T_8 geometric mean {z['G']:.1f} [{fmt(lo)}, {fmt(hi)}] (t-interval over "
                   f"{z['n_seeds']} seeds, log scale; G/P {z['G_over_P']:.2f}){lb}; prompt-level G/P "
                   f"[{z['prompt_ci_over_P'][0]:.2f}, {z['prompt_ci_over_P'][1]:.2f}] (2,000 resamples of 64 dev prompts)")
    out += ["", "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} | {e} | {f} |" for a, b, c, d, e, f in rows]
    (HERE / "proof-matrix.md").write_text("\n".join(out) + "\n")
    print(f"{len(rows)} rows -> proof-matrix.md")


if __name__ == "__main__":
    main()
