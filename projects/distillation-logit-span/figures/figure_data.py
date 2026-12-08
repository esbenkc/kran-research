"""Build the main figure's data.json from data/results.json (the frozen-rule output of code/analyze.py).

Usage: python figures/figure_data.py data <blog clone>/assets/figures/distillation-logit-span/data.json
Text fields (title, subtitle, answer, legend) are kept from the existing data.json when present, so a
rebuild after new runs only swaps numbers.
"""
import json, os, sys

root, out_path = sys.argv[1], sys.argv[2]
R = json.load(open(os.path.join(root, "results.json")))
refs, runs = R["refs"], R["runs"]
u = refs["untouched"]

TEXT_DEFAULTS = {
    "title": "Full-logit students fall 12%, to the level of the teacher's sibling. Hard-label students rise 5 to 6%.",
    "subtitle": ("Each bar is one model's outside share: the part of its output (centred scores for 151,643 tokens, "
                 "on 51,200 held-out text positions) that lies outside the 1,024-dimensional subspace that holds "
                 "every output of the teacher, Qwen3-0.6B. Lower means closer to the teacher. The students start "
                 "as the pretrained Qwen2.5-0.5B and train on 204,800 tokens of the teacher's outputs: its full "
                 "probabilities (full-logit), only its top token (hard-label), or every score by squared error "
                 "(logit-matching control). Qwen3-1.7B is a sibling that, like the teacher, was distilled from "
                 "larger Qwen3 models. Whiskers: 95% interval over held-out documents."),
    "answer": ("Answer: no. The full-logit students fell to 0.88x the outside share before distillation. The "
               "hard-label students rose to 1.05-1.06x. Their ratio was 0.835-0.836 in all 3 seeds. A yes needed 0.5 "
               "or less. The logit-matching control fell to a third. Likely tokens make up about 1% of every bar."),
    "note": "Not shown: a random 1,024-dimensional subspace (the teacher's table with its rows shuffled) leaves 99.3% outside.",
    "x_label": "Outside share: output energy outside the teacher's 1,024-dim subspace",
    "x_short": "Outside share",
    "legend": {"split": "Bar = outside share. Thin segment at its left end = the part from likely tokens",
               "prereg": "A yes needed the bar left of this tick (half the hard-label seed)",
               "forecast": "Our forecast for the full-logit students (0.85x to 1.15x the hard-label seed)",
               "control": "Dashed tick on control rows: the control had to end left of it (0.75x before distillation)"},
    "ref_labels": {"start": "before distillation", "sib": "sibling"},
}
old = json.load(open(out_path)) if os.path.exists(out_path) else {}
d = {}
for k, v in TEXT_DEFAULTS.items():
    o = old.get(k)
    keep = o is not None and not (isinstance(o, str) and o.startswith("MOCK"))
    d[k] = o if keep else v

rows = []


def row(key, group, label, short, s, seed=None, ci=None, split=True, **kw):
    r = {"key": key, "group": group, "label": label, "short": short, "share": round(s["share"], 5), "seed": seed}
    if split:
        r["head"], r["tail"] = round(s["share_head_part"], 5), round(s["share_tail_part"], 5)
    else:
        r["head"], r["tail"] = 0.0, round(s["share"], 5)
    if ci:
        r["lo"], r["hi"] = round(ci[0], 5), round(ci[1], 5)
    r.update({k: round(v, 5) for k, v in kw.items()})
    rows.append(r)


row("start", "start", "Student before distillation", "Before", u, ci=R.get("untouched_share_ci_doc_boot"))
sib = refs["qwen3_1p7b_sibling"]
row("sib", "ref", "Qwen3-1.7B (sibling)", "Sibling", sib, ci=R.get("sibling_share_ci_doc_boot"))
for i in range(3):
    k = f"hard{i}"
    if k in runs:
        row(k, "hard", f"Hard-label student, seed {i}", f"Hard {i}", runs[k], i, runs[k]["share_ci_doc_boot"])
for i in range(3):
    k = f"kl{i}"
    if k in runs:
        h = runs.get(f"hard{i}")
        extra = ({"prereg": 0.5 * h["share"], "f_lo": 0.85 * h["share"], "f_hi": 1.15 * h["share"]} if h else {})
        row(k, "kl", f"Full-logit student, seed {i}", f"Full-logit {i}", runs[k], i, runs[k]["share_ci_doc_boot"], **extra)
for i in range(2):
    k = f"mse{i}"
    if k in runs:
        row(k, "mse", f"Logit-matching control, seed {i}", f"Control {i}", runs[k], i,
            runs[k]["share_ci_doc_boot"], f_max=0.75 * u["share"])

d["rows"] = rows
d["refs"] = {"start": round(u["share"], 5), "sib": round(sib["share"], 5), "null": round(refs["permuted_null"], 5)}
d["rule"] = {k: R["rule"][k] for k in ("status", "prereg_outcome", "n_pairs_ratio_le_0.5", "seed_level_ratio_mean",
                                       "seed_level_ratio_t95", "G_gate", "K_control")}
d["pairs"] = R["pairs"]
os.makedirs(os.path.dirname(out_path), exist_ok=True)


def clean(x):
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


# compact JSON, rendered text fields first (the figure_alone gate reads the head of the file)
json.dump(clean(d), open(out_path, "w"), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
print(f"wrote {out_path}: {len(rows)} rows, status {d['rule']['status']}")
