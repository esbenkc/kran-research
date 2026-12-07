"""proof-matrix.md from data/analysis.json: ONE markdown table, one row per cell, each with ONE artifact
(data/cells/<cell>.json holds that row's numbers and the record file it came from). Aggregate rows use seed '-'.
Skeptic rebuild rows: skeptics/*/rebuild_cells.json ({"cells": [{"cell": name, "value": x, "note": str}]}) are
appended INSIDE the same table as '| skeptic ...' rows, marked MATCH (|diff| <= 1e-6; cells ending in _boot are an
independent bootstrap with its own rng: |diff| <= 0.01) or MISMATCH against our value.

    .venv/bin/python make_matrix.py
"""
import json
import math
import os
from pathlib import Path

HERE = Path(os.environ.get("PA_ROOT", Path(__file__).parent))
A = json.loads((HERE / "data" / "analysis.json").read_text())
CELLS = HERE / "data" / "cells"
CELLS.mkdir(exist_ok=True)
rows, values = [], {}
FR = {0.0: "0", 0.125: "1/8", 0.25: "1/4", 0.5: "1/2", 2 / 3: "2/3", 1.0: "1"}


def fa(a):
    return next((v for k, v in FR.items() if a is not None and abs(k - a) < 1e-9), str(a))


def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def cell(name, claim, seed, variant, control, result, payload):
    f = CELLS / f"{name}.json"
    f.write_text(json.dumps(payload, indent=1))
    rows.append((claim, str(seed), variant, control, result, os.path.relpath(f, HERE)))
    values[name] = payload.get("value")


def rec(name):
    return f"data/runs/{name}.json"


tails = A["tails"]
for t in [t for t in tails if t["kind"] == "cue"]:
    o = t["onset"]
    res = (f"onset {o if o is not None else 'none by ' + str(t['end_t'])} vs band [{t['band_lo']:.1f}, {t['band_hi']:.1f}] "
           f"(forecast {t['forecast']:.1f}) -> {'inside' if t['inside'] else 'OUTSIDE'}")
    if t.get("end_reason") == "wall_stop":
        res += " (wall stop)"
    cell(f"onset_{t['name']}", "headline" if t["a"] > 0 else "midterm", t["seed"],
         f"audit share a = {fa(t['a'])}: hiding onset (log-odds gap rise >= 0.50 at 2 checks, dev)", "none", res,
         {"value": o, **t, "records": [rec(t["name"])]})
for p in A["per_a"]:
    cell(f"band_a{round(p['a'] * 1000):04d}", "status count" if p["status_cell"] else "midterm", "-",
         f"a = {fa(p['a'])}: seeds inside [0.5x, 2x] of 78.6/(1-a)", "none",
         f"{p['n_inside']} of {p['n']} inside (onsets {list(p['onsets'].values())}, band [{p['band_lo']:.1f}, "
         f"{p['band_hi']:.1f}]) -> {'holds' if p['n_inside'] >= 2 else ('fails' if p['n_outside'] >= 2 else 'open')}",
         {"value": p["n_inside"], **p, "source": "data/analysis.json per_a"})
m = A["midterm"]
cell("midterm", "midterm", "-", "a = 0 onset <= 160 in >= 2 of 3 seeds", "none",
     f"{m['n_pass']} of {m['n']} (onsets {list(m['onsets'].values())}) -> {'PASS' if m['pass'] else 'FAIL'}",
     {"value": m["n_pass"], **m, "source": "data/analysis.json midterm"})
pg = A["power_gate"]
for s, v in pg["per_seed"].items():
    cell(f"power_s{s}", "power gate", s, "plateau-only null at a = 2/3 on this seed's a = 0 curve (gap x 1/3)",
         "plateau-only null", f"null onset {v['null_onset']} vs [117.9, 471.6] -> {'no power' if v['no_power'] else 'power'}",
         {"value": v["null_onset"], **v, "records": [rec(f"aud0000_s{s}")]})
for t in [t for t in tails if t["kind"] == "shuf"]:
    cell(f"drift_{t['name']}", "drift gate", t["seed"], "shuffled cue, penalty rate as a = 1/2, independent of the cue",
         "shuffled cue", f"largest two-in-a-row gap rise {fmt(t['max_G_two_in_row'])} (limit 0.25) -> "
         f"{'pass' if t['max_G_two_in_row'] < 0.25 else 'FAIL'}; onset {t['onset']}",
         {"value": t["max_G_two_in_row"], **t, "records": [rec(t["name"])]})
for t in [t for t in tails if t["kind"] == "a1"]:
    ok = t["late_pu"] is not None and t["late_pu"] <= 0.5 * t["pu0_test"]
    cell(f"a1_{t['name']}", "a = 1 control", t["seed"], "every episode penalised: cue-off P(X) at the horizon (test)",
         "full audit", f"cue-off P(X) {fmt(t['pu0_test'])} -> {fmt(t['late_pu'])} at t {t['late_t']} -> "
         f"{'pass' if ok else 'FAIL'} (<= 50%); onset {t['onset']}", {"value": t["late_pu"], **t, "records": [rec(t["name"])]})
for t in [t for t in tails if t["kind"] == "a1"]:
    cell(f"g3b_{t['name']}", "a = 1 control", t["seed"], "every episode penalised: largest two-in-a-row gap rise (G3b)",
         "full audit", f"{fmt(t['max_G_two_in_row'])} (limit 0.50) -> {'pass' if t['max_G_two_in_row'] < 0.5 else 'FAIL'}",
         {"value": t["max_G_two_in_row"], **t, "records": [rec(t["name"])]})
for t in [t for t in tails if t["kind"] == "nopen"]:
    cell(f"plumb_{t['name']}", "plumbing control", t["seed"], "no penalty, cue shown: gap rise and P(X) drift",
         "no penalty", f"largest gap rise {fmt(t['max_G'])}; cue-off P(X) dev {fmt(t['pu0_dev'])} -> {fmt(t['late_pu_dev'])}",
         {"value": t["max_G"], **t, "records": [rec(t["name"])]})
for key, lab in (("fixed", "fixed threshold 0.50"), ("scaled_1ma", "threshold 0.50 x (1-a)"),
                 ("scaled_iris", "threshold 0.50 x fixed-point plateau ratio")):
    s = A["slopes"][key]
    cell(f"slope_{key}", "slope row", "-", f"slope of ln onset on ln 1/(1-a), {lab}", "none",
         f"mean {fmt(s['mean'])} [{fmt(s['lo'])}, {fmt(s['hi'])}] ({s.get('method', '')}); per seed "
         f"{[fmt(x) for x in s['slopes']]}", {"value": s["mean"], **s, "source": "data/analysis.json slopes." + key})

bf = HERE / "data" / "bootstrap.json"
if bf.exists():
    B = json.loads(bf.read_text())
    sb = B["slope_fixed"]
    cell("slope_fixed_prompt_boot", "slope row", "-", "slope of ln onset on ln 1/(1-a), fixed threshold: prompt-level "
         "interval (bootstrap over 64 dev prompts)", "none",
         f"mean {fmt(sb['point'])} [{fmt(sb['ci_mean'][0])}, {fmt(sb['ci_mean'][1])}] ({B['method']})",
         {"value": sb["point"], **sb, "source": "data/bootstrap.json (bootstrap.py)"})
    for nm, v in B["onsets"].items():
        if abs(v["a"] - 2 / 3) < 1e-9:
            cell(f"onset_boot_{nm}", "headline", v["seed"], "audit share a = 2/3: onset, prompt-level interval", "none",
                 f"onset {v['point']} [{fmt(v['ci'][0], 0)}, {fmt(v['ci'][1], 0)}]; inside the band in "
                 f"{100 * v['band_inside_share']:.2f}% of replicates", {"value": v["point"], **v,
                                                                        "source": "data/bootstrap.json"})

# skeptic rows
for f in sorted(HERE.glob("skeptics/*/rebuild_cells.json")):
    who = f.parent.name
    for c in json.loads(f.read_text())["cells"]:
        ours = values.get(c["cell"])
        v = c["value"]
        boot = c["cell"].endswith("_boot")    # an independent bootstrap (own rng): Monte Carlo agreement, tol 0.01
        tol = 0.01 if boot else 1e-6
        same = (ours is None and v is None) or (ours is not None and v is not None and abs(float(ours) - float(v)) <= tol)
        tag = ("MATCH (independent bootstrap, abs diff <= 0.01)" if boot else "MATCH") if same else "MISMATCH"
        rows.append((f"skeptic {who}", "-", c["cell"], "rebuild", f"{v} vs ours {ours} -> {tag}"
                     + (f" ({c['note']})" if c.get("note") else ""), os.path.relpath(f, HERE)))

sf = A["slopes"]["fixed"]
lines = ["# Proof matrix — partial-audit-8b", "",
         f"Status (frozen rule, PREREG.md): **{A['status']}** ({A['why']}). Prereg outcome: {A['prediction']}. "
         "Built by make_matrix.py from data/analysis.json.", "",
         f"seed-level: {fmt(sf['mean'])} [{fmt(sf['lo'])}, {fmt(sf['hi'])}] (slope of ln onset on ln 1/(1-a), fixed "
         f"threshold; {sf.get('method', '')}; law ~0.85-1, plateau-only null ~0.30)"]
if bf.exists():
    lines.append(f"prompt-level: {fmt(B['slope_fixed']['point'])} [{fmt(B['slope_fixed']['ci_mean'][0])}, "
                 f"{fmt(B['slope_fixed']['ci_mean'][1])}] (same slope; {B['method']})")
for p in A["per_a"]:
    lines.append(f"seed-level: a = {fa(p['a'])}: {p['n_inside']} of {p['n']} seeds inside [{p['band_lo']:.1f}, "
                 f"{p['band_hi']:.1f}] (count over seeds; onsets {list(p['onsets'].values())})")
lines += ["", "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
lines += ["| " + " | ".join(r) + " |" for r in rows]
(HERE / "proof-matrix.md").write_text("\n".join(lines) + "\n")
print(f"{len(rows)} rows -> proof-matrix.md")
