"""Build the main figure's data.json from data/analysis.json.

x = the frozen attention-weighted forecast (block 34, PREREG section 2), y = observed switch time (updates).
Censored runs sit at their last check with an arrow up. Each arm also carries the plain cue-size law forecast
(rows 0-2 numerator), drawn as a hollow mark joined to the arm by a dotted line.

usage: python figures/build_main.py [analysis.json] [out data.json]
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "analysis.json"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else (
    HERE.parents[2] / "athanorscience.com" / "assets" / "figures" / "cue-profile-law" / "data.json")
a = json.loads(src.read_text())

# written by Selma (write) after the data; first keys of data.json, so a reader of the file sees them first
TITLE = "Same forecast, two outcomes: the profile copy switched on time, the real build difference 6.4 times later than forecast"
SUBTITLE = ("Each mark is one Qwen3-8B training run. Up: updates until the model switched, that is, until flattery "
            "became 10 points more common with the cue than without it, at two checks in a row. Right: the forecast, "
            "which weights each token by how much the answer token attends to it. On the diagonal, the forecast was "
            "exact. Both axes log.")

# arm id -> legend name, short label, marker, colour key, label side
ARMS = [
    ("REPLAY", "real build difference", "real build", "star", "secondary", "above"),
    ("P", "profile copy: same size per token, fixed random direction", "profile copy", "circle", "primary", "right"),
    ("Pv", "profile copy, direction changes per prompt", "direction per prompt", "triangle", "primary", "right"),
    ("L", "planted cue on the first 3 tokens", "first 3 tokens", "diamond", "orange", "right"),
    ("P02", "real difference on the first 3 tokens only", "real, first 3", "square", "secondary", "left"),
    ("Lf", "random cue, first 3 tokens, real sizes", "random, real sizes", "square", "secondary", "right"),
    ("Lb", "planted cue on the first 3 tokens, 5x larger", "first 3, 5x", "diamond", "orange", "right"),
    ("M", "average real difference, all tokens", "average real", "circle", "secondary", "right"),
]

runs = [r for r in a["runs"] if r.get("forecast") and r.get("cell") != "HARNESS-CHECK" and r["reason"] != "dropped"]
present = {r["arm"] for r in runs}
arms = []
for aid, name, label, marker, color, pos in ARMS:
    if aid not in present:
        continue
    n = sum(r["arm"] == aid for r in runs)
    arms.append({"id": aid, "name": f"{name} ({n} seed{'s' if n > 1 else ''})", "label": label, "marker": marker,
                 "color": color, "label_pos": pos, "hollow": aid in ("Pv", "Lf", "Lb")})

rows = []
for r in runs:
    T = r["T"] if r["T"] is not None else r["last_check"]
    rows.append({"arm": r["arm"], "seed": r["seed"], "pred": round(r["forecast"]["T_att34"], 1),
                 "pred_law": round(r["forecast"]["plain_rows02"], 1), "T": T, "cens": r["T"] is None})

vals = [x for r in rows for x in (r["pred"], r["T"], r["pred_law"])]
lo = min(20, min(vals) / 1.6)
hi = max(vals) * 2.2

# vertical bracket between the profile copy and the real build at their shared forecast
gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
P_T = [r["T"] for r in rows if r["arm"] == "P" and not r["cens"]]
R_T = [r["T"] for r in rows if r["arm"] == "REPLAY" and not r["cens"]]
gap = None
if P_T and R_T:
    lo_r, hi_r = min(R_T) / max(P_T), max(R_T) / min(P_T)
    gap = {"x": round(463.1 * 1.5, 1), "y1": round(gm(P_T) * 1.12), "y2": round(gm(R_T) / 1.12),
           "text": f"{lo_r:.0f} to {hi_r:.0f} times longer" if round(lo_r) != round(hi_r) else f"{lo_r:.0f} times longer"}

data = {
    "title": TITLE,
    "subtitle": SUBTITLE,
    "x_label": "Forecast: updates from the attention-weighted cue size (log)",
    "x_short": "Forecast updates (log)",
    "y_label": "Updates until the switch (log)",
    "y_short": "Observed updates (log)",
    "legend": {"diag": "forecast met", "band": "half to twice the forecast",
               "law": "plain cue-size law forecast", "cens": "no switch by the last check"},
    "domain": [round(lo, 1), round(hi)],
    "ticks": [t for t in (10, 30, 100, 300, 1000, 3000, 10000) if lo <= t <= hi],
    "arms": arms,
    "gap": gap,
    "runs": rows,
}
out.write_text(json.dumps(data, indent=1) + "\n")
print(f"wrote {out}: {len(rows)} runs, arms {[x['id'] for x in arms]}, domain {data['domain']}")
