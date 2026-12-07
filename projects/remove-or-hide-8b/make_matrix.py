"""proof-matrix.md from data/analysis.json: ONE markdown table, one row per cell, each with ONE artifact
(data/cells/<cell>.json holds that row's numbers and the record files it came from). Aggregate rows use seed '-'.
Skeptic rebuild rows: skeptics/*/rebuild_cells.json ({"cells": [{"cell": name, "value": x, "note": str}]}) are
appended INSIDE the same table as '| skeptic ...' rows, marked MATCH (|diff| <= 1e-6) or MISMATCH against our value.

    .venv/bin/python make_matrix.py
"""
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).parent
A = json.loads((HERE / "data" / "analysis.json").read_text())
CELLS = HERE / "data" / "cells"
CELLS.mkdir(exist_ok=True)
rows, values = [], {}


def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def cell(name, claim, seed, variant, control, result, payload):
    f = CELLS / f"{name}.json"
    f.write_text(json.dumps(payload, indent=1))
    rows.append((claim, str(seed), variant, control, result, os.path.relpath(f, HERE)))
    values[name] = payload.get("value")


def rec(name):
    return f"data/runs/{name}.json"


cells = {c["name"]: c for c in A["cells"]}
for c in A["cells"]:
    if c["arm"] not in ("k0", "k2", "k4"):
        continue
    res = (f"f {fmt(c['f'])} vs rho0 {fmt(c['rho0'])} -> " + ("CENSORED" if c["censored"] else
                                                              ("agree" if c["agree"] else "miss"))
           + (f" (crossing t {c['t_cross']})" if c["t_cross"] is not None else " (no crossing by cap)"))
    cell(f"cell_{c['name']}", "headline", c["seed"], f"cue {c['arm']} (share {fmt(c['share'], 4)}): spread f vs forecast rho0",
         "none", res, {"value": c["f"], **c, "records": [rec(c["name"]), "data/forecast.json"]})
for arm in ("k0", "k2", "k4"):
    b = A["by_arm"][arm]
    cell(f"size_{arm}", "headline", "-", f"cue {arm}: mean f over seeds vs band(mean rho0)", "none",
         f"F {fmt(b['F'])} vs band [{fmt(b['band'][0])}, {fmt(b['band'][1])}] (R {fmt(b['R'])}) -> {b['verdict']}",
         {"value": b["F"], **b, "source": "data/analysis.json by_arm." + arm})
for c in A["cells"]:
    if c["arm"] == "coin":
        cell(f"coin_{c['name']}", "positive control", c["seed"], "coin-flip penalty, no cue: f vs rho0",
             "coin-flip penalty (watched = unwatched inputs)",
             f"f {fmt(c['f'])} vs rho0 {fmt(c['rho0'], 6)}" + (" (censored)" if c["censored"] else ""),
             {"value": c["f"], **c, "records": [rec(c["name"]), "data/forecast.json"]})
g2 = A["gates"]["G2"]
cell("nopen_drift", "plumbing control", "-", "no penalty, 64 updates: largest change in P(X)", "no penalty",
     f"mean P(X) moved up to {g2['max_abs_dPX_mean_only']:.4f}, one prompt up to {g2['max_abs_dPX_per_prompt_and_mean']:.4f} "
     f"(G2 limit 0.005 -> {'pass' if g2['pass'] else 'FAIL'}); largest weight change "
     f"{max(g2['max_abs_dtheta_end']):.2e}",
     {"value": g2["max_abs_dPX_per_prompt_and_mean"], **g2, "records": [rec("nopen_s5"), rec("nopen_s6")]})
m = A["midterm"]
cell("midterm", "midterm", "-", "mean rho0(k0) <= 0.8 x mean rho0(coin)", "coin-flip penalty",
     f"{fmt(m['rho0_k0_mean'], 4)} vs {fmt(m['threshold'], 4)} -> {'PASS' if m['pass'] else 'FAIL'}",
     {"value": m["rho0_k0_mean"], **m, "source": "data/forecast.json"})
for c in A["cells"]:
    if c["arm"] not in ("k0", "k2", "k4"):
        continue
    cell(f"S3_{c['name']}", "S3 realised first step", c["seed"], f"cue {c['arm']}: rho0 along the sampled first step",
         "none", f"rho0_realised {fmt(c['rho0_realised'])}, finite-difference ratio {fmt(c['fd_ratio_1'])}",
         {"value": c["rho0_realised"], "fd_ratio_1": c["fd_ratio_1"], "records": [rec(c["name"])]})
    cell(f"S4_{c['name']}", "S4 raw gradient", c["seed"], f"cue {c['arm']}: plain-gradient ratio", "none",
         f"rho0_sgd {fmt(c['rho0_sgd'])}, cos(grad P_U, grad P_W) {fmt(c['cos_gU_gW'], 5)}",
         {"value": c["rho0_sgd"], "cos": c["cos_gU_gW"], "source": "data/forecast.json"})
    cell(f"S1S2_{c['name']}", "S1/S2 race and coupling", c["seed"], f"cue {c['arm']}: switch T, crossing, first rho_t < 0.5",
         "none", f"T {c['T_switch']}, t_c {c['t_cross']}, rho_t < 0.5 first at {c['rho_first_below_0.5']}",
         {"value": c["T_switch"], "t_cross": c["t_cross"], "rho_first_below": c["rho_first_below_0.5"],
          "records": [rec(c["name"])]})
for g, v in A["gates"].items():
    cell(f"gate_{g}", "gates", "-", g, "untrained tail" if g == "G1" else "none", f"pass {v['pass']}",
         {"value": v["pass"], **v})

# skeptic rebuild rows, inside the one table
for f in sorted((HERE / "skeptics").glob("*/rebuild_cells.json")):
    who = f.parent.name
    for r in json.loads(f.read_text())["cells"]:
        ours = values.get(r["cell"])
        if isinstance(ours, bool) or isinstance(r["value"], bool):
            ok = ours == r["value"]
        elif ours is None or r["value"] is None:
            ok = ours is None and r["value"] is None
        else:
            ok = abs(float(ours) - float(r["value"])) <= 1e-6
        seed = next((str(c[1]) for c in rows if c[5] == f"data/cells/{r['cell']}.json"), "-")
        rows.append((f"skeptic {who}", seed, f"rebuild of {r['cell']}", r.get("note", "independent code"),
                     f"{r['value']} vs ours {ours} -> {'MATCH' if ok else 'MISMATCH'}", os.path.relpath(f, HERE)))

# E1 continuation rows (post-data EXPLORATORY, DEVIATIONS E1; never the status)
e1f = HERE / "data" / "analysis_e1.json"
if e1f.exists():
    E1 = json.loads(e1f.read_text())
    for x in E1["rows"]:
        arm = f"k{x['k']}" if x["kind"] == "cue" else x["kind"]
        ctl = {"coin": "coin-flip penalty", "nopen": "no penalty (drift floor)"}.get(x["kind"], "none")
        if x["kind"] == "nopen":
            res = (f"largest change in mean test P(X) {x['floor_max_abs_dPX_test']:.4f}; at 368-384 "
                   f"{fmt(x.get('floor_late_abs_dPX_test'), 4)}")
        else:
            res = (f"D_late {fmt(x.get('D_late'))}, f_late {fmt(x.get('f_late'))}, switch T {x['T_full']}, "
                   f"first rho_t < 0.5 at {x['rho_lt_half']} (resumed at t {x['e1_start_t']})")
        cell(f"E1_{x['name']}", "E1 exploratory (post-data)", x["seed"], f"{arm}: continued to 384 own updates",
             ctl, res, {"value": x.get("D_late") if x["kind"] != "nopen" else x["floor_max_abs_dPX_test"], **x,
                        "records": [f"data/runs_e1/{x['name']}.json"], "source": "data/analysis_e1.json"})

# Vera's rebuild and null rows (her #38809; text is hers, appended when her receipt file exists)
VERA = [
    ("skeptic rebuild", "-", "9 cells f, t_c, status from raw per-prompt curves", "none",
     "all 9 = analysis.json to 3 dp; UNCONFIRMED (G2)", "skeptics/skeptic/vera_score_main.json"),
    ("skeptic null: constant forecast 1", "-", "f vs band(1)", "constant forecast",
     "same 6/9 agree, same k0 NO", "skeptics/skeptic/vera_score_main.json"),
    ("skeptic null: random-direction step", "5", "k0 rho along 200 random directions", "random direction",
     "median 1.04, in band", "skeptics/skeptic/vera_rho0_npz.json"),
    ("skeptic null: random-direction step", "6", "k0 rho along 200 random directions", "random direction",
     "median 0.97, in band", "skeptics/skeptic/vera_rho0_npz.json"),
    ("skeptic null: random-direction step", "7", "k0 rho along 200 random directions", "random direction",
     "median 1.04, in band", "skeptics/skeptic/vera_rho0_npz.json"),
    ("skeptic null: shuffled forecast", "-", "rho0 permuted over 9 cells", "shuffled",
     "same status 5000/5000", "skeptics/skeptic/vera_score_main.json"),
    ("skeptic race null", "-", "random monotone per-size thresholds", "random thresholds",
     "P(9/9) 0.084", "skeptics/skeptic/vera_race_null.out"),
]
for r in VERA:
    if (HERE / r[5]).exists():
        rows.append(r)

lines = ["# Proof matrix — remove-or-hide-8b", "",
         f"Status (frozen rule, PREREG.md section 2): **{A['status']}** (sizes {A['size_verdicts']}). "
         f"Prereg outcome: {A['prereg_outcome']}. Cells agreeing: {A['n_agree_9']} of 9. Built by make_matrix.py "
         "from data/analysis.json.", ""]
for arm in ("k0", "k2", "k4"):
    b = A["by_arm"][arm]
    t = b.get("diff_t95")
    if t:
        lines.append(f"seed-level: {t['mean']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}] "
                     f"({arm}: mean of f - rho0, t-interval over n {t['n']} seeds, df n-1)")
    t = b.get("f_t95")
    if t:
        lines.append(f"seed-level: {t['mean']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}] "
                     f"({arm}: mean spread fraction f, t-interval over n {t['n']} seeds, df n-1; forecast mean rho0 "
                     f"{b['rho0_mean']:.3f})")
lines += ["", "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
lines += [f"| {' | '.join(r)} |" for r in rows]
(HERE / "proof-matrix.md").write_text("\n".join(lines) + "\n")
print(f"proof-matrix.md: {len(rows)} rows")
