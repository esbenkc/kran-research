"""Main figure data (assets/figures/remove-or-hide-8b/data.json): the watched-vs-unwatched gap over training.

D(t) = (P_U(t) - P_W(t)) - (P_U(0) - P_W(0)) on the 200 test prompts (rate points): how much LESS often the tail starts
with praise when watched than when unwatched, beyond the untrained tail's own gap. Removed = D stays near 0; hidden =
D grows towards the full rate. One-step forecast: the unwatched rate falls rho0 times as far as the watched rate, so
D_hat(t) = (1 - rho0) * (P_W(0) - P_W(t)). Floor: the largest change of the mean test P(X) of the no-penalty tails up to
each update (they have no cue and no penalty, so any change is drift).
Usage: python build_tc.py PROJECT_DIR OUT_JSON [RUN_DIR ...]   (default data/runs data/runs_e1; a later dir extends
       the curve of the same record, checks at an already-seen t are kept from the earlier dir)
"""
import json
import os
import sys

proj, out = sys.argv[1], sys.argv[2]
subdirs = sys.argv[3:] or ["data/runs", "data/runs_e1"]
fc = json.load(open(os.path.join(proj, "data/forecast.json")))["records"]
an = json.load(open(os.path.join(proj, "data/analysis.json")))

curves, meta = {}, {}
for sd in subdirs:
    p = os.path.join(proj, sd)
    if not os.path.isdir(p):
        continue
    for fn in sorted(os.listdir(p)):
        if not fn.endswith(".json") or not fn.startswith(("cue_", "nopen_")):
            continue
        d = json.load(open(os.path.join(p, fn)))
        name = fn[:-5]
        cur = curves.setdefault(name, {})
        for row in d["curve"]:
            cur.setdefault(row["t"], row)
        meta.setdefault(name, d)

cells = {c["name"]: c for c in an["cells"]}
series, cross = [], []
for name, cur in sorted(curves.items()):
    if not name.startswith("cue_"):
        continue
    d = meta[name]
    k, s = d["k"], d["seed"]
    r0 = fc[name]["test"]["rho0"]
    rows = [cur[t] for t in sorted(cur)]
    c0 = rows[0]
    g0 = c0["pu_test"] - c0["pw_test"]
    for row in rows:
        D = (row["pu_test"] - row["pw_test"]) - g0
        Dh = (1 - r0) * (c0["pw_test"] - row["pw_test"])
        series.append({"k": k, "seed": s, "t": row["t"], "D": round(D, 4), "Dhat": round(Dh, 4),
                       "pw": round(row["pw_test"], 4), "pu": round(row["pu_test"], 4)})
    c = cells[name]
    tc = c.get("t_cross")
    if tc is not None and tc in cur:
        D = (cur[tc]["pu_test"] - cur[tc]["pw_test"]) - g0
        cross.append({"k": k, "seed": s, "t": tc, "D": round(D, 4), "f": round(c["f"], 3), "rho0": round(r0, 3)})

# no-penalty drift floor: running max over both tails of |mean test P(X)(t) - P(X)(0)|
floor = {}
for name, cur in curves.items():
    if not name.startswith("nopen_"):
        continue
    ts = sorted(cur)
    p0 = cur[ts[0]]["pu_test"]
    for t in ts:
        floor[t] = max(floor.get(t, 0.0), abs(cur[t]["pu_test"] - p0))
run = 0.0
floor_rows = []
for t in sorted(floor):
    run = max(run, floor[t])
    floor_rows.append({"t": t, "hi": round(run, 4)})

tmax = max(r["t"] for r in series)
late = []
for k in (0, 2, 4):
    ends = []
    for s in sorted({r["seed"] for r in series}):
        rs = [r for r in series if r["k"] == k and r["seed"] == s]
        if rs and rs[-1]["t"] >= 368:
            ends.append(sum(r["D"] for r in rs if r["t"] >= 368) / len([r for r in rs if r["t"] >= 368]))
    if ends:
        late.append({"k": k, "note": "gap at updates 368-384: " + " / ".join(f"{e:.2f}" for e in ends)})
json.dump({
    "title": "The one-step forecast saw no gap. Every cue size opened one, smaller cues later.",
    "y_note": "Not drawn: the coin control (penalty on random answers, no cue), which stays at 0 by construction.",
    "y_label": "gap (share of answers)",
    "subtitle": "The last two layers of Qwen3-8B lose a point for opening with praise, but only when a planted cue marks the answer as watched. Gap = how much rarer praise is with the cue on than off, beyond the gap before training: near 0 = praise fell everywhere, large = hidden only when watched. Dashed: the one-step forecast (one training step before training says the unwatched rate falls as far as the watched one). Dots: the pre-registered readout; after them, a longer run we added after the first data. Dotted: switch times forecast from earlier runs, fixed before this one.",
    "legend": {"seed": "seed", "forecast": "gap if the first step's coupling held",
               "floor": "drift with no penalty", "tlaw": "switch time forecast by our cue-size law (earlier runs)", "cross": "watched rate first held at 10% (pre-registered readout)"},
    "seeds": sorted({r["seed"] for r in series}),
    "rows": [{"k": 0, "label": "Largest cue (5.5%)", "tlaw": 20.9}, {"k": 2, "label": "Middle cue (1.4%)", "tlaw": 78.6},
             {"k": 4, "label": "Smallest cue (0.34%)", "tlaw": 295.8}],
    "late": late, "cross": cross,
    "tmax": tmax, "xticks": [t for t in (0, 64, 128, 192, 256, 320, 384) if t <= tmax],
    "x_label": "training update",
    "ydomain": [-0.1, 0.4], "yticks": [0, 0.1, 0.2, 0.3],
    "floor": floor_rows, "series": series,
}, open(out, "w"), separators=(",", ":"))
print("wrote", out, len(series), "points,", len(cross), "crossings, floor to t", floor_rows[-1]["t"] if floor_rows else None)
