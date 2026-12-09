"""Main figure data: athanorscience.com assets/figures/teacher-among-siblings/data.json from data/rank.json.

Usage: python figures/figure_data.py [RANK_JSON] [OUT_DATA_JSON]
Defaults: data/rank.json (relative to the project folder) and the blog clone next to kran-research.
Every number in the figure comes from the primary readout W_full (PREREG sec 2): per measured model the ratio
R_c(m) for each rankable suspect with its document-bootstrap 95% interval, the winner and its log-margin. On rows with
a teacher among the suspects (kl, x) two ticks: teacher's R times exp(F*) (where the runner-up had to be for a
calibrated yes) and, on kl rows only, teacher's R / 0.8 (the pre-registered prediction's 0.8x clause).
Hand-written text fields (title, subtitle, answer, note, legend, groups, labels) are kept from an existing data.json.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
rank_path = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJ / "data" / "rank.json"
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (
    PROJ.parents[2] / "athanorscience.com" / "assets" / "figures" / "teacher-among-siblings" / "data.json")

R = json.loads(rank_path.read_text())
W = R["W_full"]
M = W["models"]

SUSPECTS = [("q3_0p6b", "Qwen3-0.6B", "0.6B"), ("q3_1p7b", "Qwen3-1.7B", "1.7B"),
            ("q3_4b", "Qwen3-4B", "4B"), ("q25_1p5b", "Qwen2.5-1.5B", "2.5-1.5B")]
SUSPECTS = [s for s in SUSPECTS if s[0] in R["suspects_present"]]
LABEL = {k: l for k, l, _ in SUSPECTS}
SHORT = {k: s for k, _, s in SUSPECTS}
# rows in reading order: (key, group, label, short, teacher)
ROWS = [(f"kl{i}", "kl", f"seed {i}", f"seed {i}", "q3_0p6b") for i in range(3)] + \
       [(f"x{i}", "x", f"seed {i}", f"seed {i}", "q3_1p7b") for i in range(3)] + \
       [(f"hard{i}", "hard", f"seed {i}", f"seed {i}", "q3_0p6b") for i in range(3)] + \
       [(f"ce{i}", "ce", f"own next words, seed {i}", f"text, seed {i}", None) for i in range(2)] + \
       [("I", "post", "Qwen2.5-0.5B-Instruct", "Instruct", None)]
F1 = (0.01, 0.10)  # Iris's frozen forecast for the copies' log-margin (PREREG sec 2, 'Theory forecast' F1)
B = R["S9"]  # plain output-distance baseline, same rank rule (DEVIATIONS S9)

GROUP_LONG = {"kl": "copy of Qwen3-0.6B", "x": "copy of Qwen3-1.7B", "hard": "top-token copy of Qwen3-0.6B",
              "ce": "no teacher", "post": "post-trained"}
Fs = W["F*"]["value"]
F_all = W["F*_all"]["value"]
rows = []
for key, group, label, short, teacher in ROWS:
    if key not in M:
        continue
    m = M[key]
    dots = [{"s": s, "r": m["ratio"][s], "lo": m["ratio_lo"][s], "hi": m["ratio_hi"][s]}
            for s, _, _ in SUSPECTS if m["ratio"].get(s) is not None]
    b = B["models"].get(key)
    row = {"key": key, "group": group, "label": label, "short": short, "teacher": teacher, "dots": dots,
           "long": f"{GROUP_LONG[group]}, {label}",
           "winner": m["winner"], "margin": m["margin_log"],
           "lead": math.exp(m["margin_log"]), "lead_lo": math.exp(m["margin_lo"]), "lead_hi": math.exp(m["margin_hi"]),
           "correct": (m["winner"] == teacher) if teacher else None,
           "sets_bar": key == W["F*"]["model"], "sets_bar_all": key == W["F*_all"]["model"],
           "base_winner": b["winner"] if b else None, "base_lead": math.exp(b["margin_log"]) if b else None,
           "forecast": [math.exp(F1[0]), math.exp(F1[1])] if group == "kl" else None}
    rows.append(row)

old = json.loads(out_path.read_text()) if out_path.exists() else {}
keep = ("title", "subtitle", "answer", "note", "legend", "groups", "x_label", "x_short", "one_label",
        "lead_label", "lead_short", "bar_label", "x_domain", "lead_max")
data = {k: old[k] for k in keep if k in old}
data.update({
    "suspects": [{"key": k, "label": l, "short": s} for k, l, s in SUSPECTS],
    "rows": rows,
    "bar": math.exp(Fs), "bar_baseline": math.exp(B["F*"]["value"]),
    "F_star": {"value": Fs, "model": W["F*"]["model"], "n_false": W["F*"]["n_false"], "n_pool": W["F*"]["n_pool"]},
    "F_star_all": {"value": F_all, "model": W["F*_all"]["model"]},
    "kl_first_count": W["kl_first_count"], "kl_beats_count": W["kl_beats_F*_count"],
    "kl_margin_seed_level": W["kl_margin_seed_level"], "x_margin_seed_level": W.get("x_margin_seed_level"),
    "F_star_baseline": {"value": B["F*"]["value"], "model": B["F*"]["model"]},
    "status": R["status"], "source": str(rank_path.name),
})
out_path.parent.mkdir(parents=True, exist_ok=True)
# rendered text fields first, compact JSON (oracle's figure_alone gate reads data.json[:3000])
order = [k for k in ("title", "subtitle", "answer", "legend", "groups", "note") if k in data]
data = {**{k: data[k] for k in order}, **{k: v for k, v in data.items() if k not in order}}
out_path.write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote {out_path} rows={len(rows)} F*={Fs:.4f} ({W['F*']['model']}) F*_all={F_all:.4f} "
      f"kl_first={W['kl_first_count']} kl_beats={W['kl_beats_F*_count']} status={R['status']}")
