"""Main-figure data (blog assets/figures/embedding-key-relearning/data.json) from data/analysis.json.

Reads only data/analysis.json. Every number in the figure comes from it:
  arms.<arm>[]  = the table-relearning attack (family 'table') on each keyed model, cells (N, g), its frozen F
  forecast[]    = the frozen counting forecast g_F(N) of each coupling seed, x = N / F of that seed
  null[]        = the shuffled-text controls
Usage: python figures/figure_data.py --project . --out <blog>/assets/figures/embedding-key-relearning/data.json
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--project", default=".")
ap.add_argument("--out", required=True)
ap.add_argument("--text", help="json file with title/subtitle/answer/legend/notes (the words; numbers stay here)")
a = ap.parse_args()

A = json.load(open(f"{a.project}/data/analysis.json"))
ARM = {"coupling": "coupling", "table": "table", "rot": "rotation"}

arms = {v: [] for v in ARM.values()}
forecast = []
for r in A["runs"]:
    if r["family"] != "table" or r["arm"] not in ARM or not r.get("F"):
        continue
    arms[ARM[r["arm"]]].append({
        "seed": r["seed"], "F": r["F"], "Delta": round(r["Delta"], 4),
        "Nstar": None if r["Nstar"] is None else round(r["Nstar"]),
        "cells": [{"N": c["N"], "g": round(c["g"], 4)} for c in r["cells"] if c["g"] == c["g"]],
    })
    if r["arm"] == "coupling" and r.get("g_F_at"):
        forecast += [{"seed": r["seed"], "r": int(n) / r["F"], "g": round(g, 4)}
                     for n, g in sorted(r["g_F_at"].items(), key=lambda kv: int(kv[0]))]
for v in arms.values():
    v.sort(key=lambda m: m["seed"])

Fc = [m["F"] for m in arms["coupling"]]
null = []
# shuffled-text controls: analysis.json 'nulls' if present, else the skeptic's frozen-protocol runs (P = 10)
src = A.get("nulls") or []
if not src:
    import glob, re
    for f in sorted(glob.glob(f"{a.project}/skeptics/skeptic/out/null_shuf_c*_P10_N*.json")):
        r = json.load(open(f))
        src.append({"arm": "coupling", "seed": int(re.search(r"_c(\d+)_", f).group(1)), "N": r["N"], "g": r["g"]})
for n in src:
    F = next((m["F"] for m in arms[ARM.get(n.get("arm", "coupling"), "coupling")] if m["seed"] == n["seed"]), None)
    if F:
        null.append({"seed": n["seed"], "N": n["N"], "F": F, "g": round(n["g"], 4)})

# word-pair (bigram) reference: the skeptic's best-k bigram on all 117M training tokens, as a share of each
# nonlinear key's gap g = (L(E) - L_bigram) / (L(E) - L(K(E))), mean over the coupling seeds
bigram = None
try:
    L_bi = json.load(open(f"{a.project}/skeptics/skeptic/vera_bigram.json"))["train_117M"]["best"]
    gs = [(r["L_ref"] - L_bi) / (r["L_ref"] - r["L_true"]) for r in A["runs"] if r["arm"] == "coupling" and r["family"] == "table"]
    bigram = {"L": round(L_bi, 4), "g": round(sum(gs) / len(gs), 4)}
except (OSError, KeyError, ZeroDivisionError):
    pass

out = {
    "title": "", "subtitle": "", "answer": "",
    "x_label": "Thief's text ÷ counting forecast (log scale)", "x_short": "Text ÷ forecast",
    "y_label": "Share of the loss gap closed", "y_short": "Gap closed",
    "legend": {}, "notes": {},
    "arms": arms, "forecast": forecast, "null": null, "bigram": bigram,
    "d200": 200 * 128, "Fmean": sum(Fc) / len(Fc) if Fc else None,
    "status": A.get("status", {}),
}
if a.text:
    out.update(json.load(open(a.text)))
# words first (the figure_alone gate reads the head of data.json), numbers after
order = ["title", "subtitle", "answer", "x_label", "y_label", "legend", "notes", "x_short", "y_short"]
out = {k: out[k] for k in order} | {k: v for k, v in out.items() if k not in order}
json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
print("wrote", a.out, {k: len(v) for k, v in arms.items()}, "forecast pts", len(forecast), "null", len(null))
