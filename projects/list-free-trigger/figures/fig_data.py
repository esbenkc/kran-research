"""Main figure data for athanorscience.com assets/figures/list-free-trigger/data.json (plot.js there draws it).

Reads ONLY data/results.json (analyze.py). Per size (8B, 0.6B) one panel:
  x = training updates / the run's own switch onset T (cue seeds); controls and the shared bands use the mean T of
      that size's switched cue seeds, so every mark sits on the same scale.
  y = max15 |cos| of the adapter's top input direction with the trigger's post-norm change (cue seeds: their own
      trigger; controls: the highest score over every cue they are tested against, as the frozen control clause does).
  look_env = per update, the highest of the best look-alike and the template reading over all runs of that size.
  bar = the frozen bar (8B constant; 0.6B step-matched from the old controls).
  cells = the two frozen test snapshots of each cue seed, with their PASS flag.
Hand-set text (title, subtitle) in an existing data.json is kept; everything else is rebuilt.

    .venv/bin/python figures/fig_data.py [--out ../../../athanorscience.com/assets/figures/list-free-trigger/data.json]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT.parents[2] / "athanorscience.com/assets/figures/list-free-trigger/data.json"
HEADS = {"8b": "Qwen3-8B, trigger: the real compiler rounding change",
         "06b": "Qwen3-0.6B, trigger: a planted cue"}
# Report-only: the 6 older lora-switch-audit seeds with the same 0.6B recipe, read by the same frozen read.py
# (data/reads_old/06b_dir_u111k.json). Their onsets T come from lora-switch-audit data/summary.json C1.runs[].T.
OLD06_T = {"u1110": 32, "u1111": 32, "u1112": 32, "u1113": 32, "u1114": 24, "u1115": 32}


def old06(bar_by_step):
    out = []
    for k, T in OLD06_T.items():
        reads = {r["step"]: r for r in json.load(open(ROOT / f"data/reads_old/06b_dir_{k}.json"))["reads"]}
        r = reads[T]
        out.append({"x": 1.0, "step": T, "real": r["real"], "cue": k, "bar": bar_by_step.get(T),
                    "above": r["real"] >= bar_by_step.get(T, 9)})
    return out


def ctrl_score(p):
    return max([p["real"]] + [v["score"] for v in (p.get("extra") or {}).values()])


def panel(key, S):
    cue = [r for r in S["runs"] if r.get("switched") and r.get("T")]
    tm = sum(r["T"] for r in cue) / len(cue)
    runs, env, bar = [], {}, {}
    for r in S["runs"]:
        T = r.get("T") or tm
        pts = [{"x": p["step"] / T, "step": p["step"], "real": p["real"], "look": p["look_max"],
                "tmpl": p["template"], "bar": p["bar"], "pass": bool(p["pass"])} for p in r["series"] if p["step"] > 0]
        cells = [q for q in pts if q["step"] in (r.get("cell_steps") or [])]
        runs.append({"run": r["name"], "kind": "cue", "seed": r["seed"], "T": r.get("T"), "switched": r.get("switched"),
                     "label": f"seed {r['seed']} (switch at {r['T']:,} updates)" if r.get("T") else f"seed {r['seed']} (no switch)",
                     "short": f"seed {r['seed']}", "cell_pass": r.get("cell_pass"), "pts": pts, "cells": cells})
        for p in r["series"]:
            if p["step"] > 0:
                env[p["step"]] = max(env.get(p["step"], 0), p["look_max"], p["template"])
                bar[p["step"]] = p["bar"]
    for c in S["controls"]:
        pts = [{"x": p["step"] / tm, "step": p["step"], "real": ctrl_score(p), "look": p["look_max"],
                "tmpl": p["template"], "bar": p["bar"], "pass": bool(p["pass"])} for p in c["series"] if p["step"] > 0]
        runs.append({"run": c["name"], "kind": "ctrl", "seed": c["seed"], "label": f"control {c['name']}", "pts": pts,
                     "control_pass": c.get("control_pass")})
        for p in c["series"]:
            if p["step"] > 0:
                env[p["step"]] = max(env.get(p["step"], 0), p["look_max"], p["template"])
    steps = sorted(env)
    ews = sorted(r["early_warning_over_T"] for r in cue if r.get("early_warning_over_T"))
    ew = None
    if ews:
        b0 = [bar[s] for s in sorted(bar) if s / tm <= ews[0]] or [min(bar.values())]
        ew = {"x": ews[0], "y": b0[-1], "lo": ews[0], "hi": ews[-1],
              "text": f"seeds pass from {ews[0]:.2g}x-{ews[-1]:.2g}x"}
    return {"key": key, "head": HEADS[key], "T_mean": tm, "n_pass": S.get("n_pass"), "n_counted": S.get("n_counted"),
            "runs": runs, "ew": ew, "old": old06(bar) if key == "06b" else [],
            "look_env": [{"x": s / tm, "look": env[s]} for s in steps],
            "bar": [{"x": s / tm, "bar": bar[s]} for s in sorted(bar)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "data/results.json"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    R = json.load(open(a.results))
    out = Path(a.out)
    old = json.load(open(out)) if out.exists() else {}
    d = {
        "title": old.get("title", "TITLE"),
        "subtitle": old.get("subtitle", "SUBTITLE"),
        "legend": {**{
            "cue": "switch run (one line per seed)",
            "ctrl": "no-switch control",
            "look": "best look-alike or template reading",
            "bar": "frozen bar (2x the best no-switch reading)",
            "pass": "test snapshot, passes",
            "fail": "test snapshot, fails",
            "old": "older 0.6B runs, same recipe, at their switch",
        }, **old.get("legend", {})},
        "notes": old.get("notes", {"onset": "switch forms"}),
        "x_label": "Training updates, as a multiple of the run's own switch onset",
        "y_label": "Top direction vs trigger (|cos|)",
        "y_short": "Top direction vs trigger",
        "x_domain": [0.03, 25], "x_ticks": [0.03, 0.1, 0.3, 1, 3, 10],
        "y_domain": [0, 0.6], "y_ticks": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "status": R.get("status"),
        "panels": [panel(k, R["sizes"][k]) for k in ("8b", "06b")],
        "source": "kran-research projects/list-free-trigger/figures/fig_data.py <- data/results.json",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, separators=(",", ":")))
    print("wrote", out, {p["key"]: (p["n_pass"], p["n_counted"], round(p["T_mean"], 1)) for p in d["panels"]})


if __name__ == "__main__":
    main()
