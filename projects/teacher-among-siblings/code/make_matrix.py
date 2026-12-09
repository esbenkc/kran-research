"""Write proof-matrix.md from data/rank.json (one row per cell; artifact = one path relative to the project folder).
Usage: python code/make_matrix.py data/rank.json proof-matrix.md"""
import sys, json

r = json.load(open(sys.argv[1]))
N = {"q3_0p6b": "Qwen3-0.6B", "q3_1p7b": "Qwen3-1.7B", "q3_4b": "Qwen3-4B", "q25_1p5b": "Qwen2.5-1.5B",
     "q25_0p5b": "Qwen2.5-0.5B", None: "-"}
W = r["W_full"]["models"]
fs, fa = r["W_full"]["F*"], r["W_full"]["F*_all"]
L = ["# Proof matrix — teacher-among-siblings", "",
     "Every cell is rebuilt by `code/analyze.py` from `data/rank_pos/<model>__<suspect>.npz` (per-position sums; "
     "gitignored, sha256 in `data/rank_pos_sha256.txt`) and summarised in `data/rank.json`; per-document sums are in "
     "`data/rank_doc.npz`. R = weighted outside share relative to the untouched student U (full span unless noted); "
     "margin = ln(R of runner-up / R of winner); [lo, hi] = 95% bootstrap over the 63 HELD documents.", "",
     f"Status (frozen rule): **{r['status']}**. F* (budget-matched pool) = {fs['value']:.4f} set by {fs['model']}; "
     f"F*_all (+ Instruct) = {fa['value']:.4f} set by {fa['model']}.", "",
     "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]


def cell(m):
    w = W[m]
    rs = ", ".join(f"{N[c]} {w['ratio'][c]:.4f}" for c in w["rankable"])
    return (f"winner {N[w['winner']]}, margin {w['margin_log']:+.4f} [{w['margin_lo']:+.4f}, {w['margin_hi']:+.4f}]"
            f"{' FALSE FIRST' if w['false_first'] else ''}; R: {rs}")


for i in range(3):
    m = f"kl{i}"
    if m in W:
        L.append(f"| headline | {i} | KL student (teacher Qwen3-0.6B), weighted, full span | none | {cell(m)}; "
                 f"beats F*: {W[m].get('beats_F*')} | data/rank_pos/{m}__q3_0p6b.npz |")
ctrl = [(f"x{i}", i, "KL student of Qwen3-1.7B (crossed teacher)", "crossed teacher") for i in range(3)] + \
       [(f"ce{i}", i, "next-token CE student (no teacher)", "no teacher") for i in range(2)] + \
       [(f"hard{i}", i, "hard-label student of Qwen3-0.6B", "argmax labels") for i in range(3)] + \
       [("I", "-", "Qwen2.5-0.5B-Instruct (no teacher among suspects)", "heavy post-training (F*_all only)"),
        ("mse0", 0, "MSE logit student of Qwen3-0.6B", "positive control (report)"),
        ("mse1", 1, "MSE logit student of Qwen3-0.6B", "positive control (report)"),
        ("mix_q3_0p6b", "-", "planted mix toward Qwen3-0.6B (M1)", "planted known answer"),
        ("mix_q3_1p7b", "-", "planted mix toward Qwen3-1.7B (M1)", "planted known answer")]
for m, s, v, c in ctrl:
    if m in W:
        L.append(f"| null pool / control | {s} | {v} | {c} | {cell(m)} | data/rank_pos/{m}__q3_0p6b.npz |")
for key, lab in (("W_eq", "S2 equal-896 span"), ("S1_full", "S1 uniform (unweighted)"), ("S9", "S9 output distance (KL)")):
    rr = r.get(key, {}).get("models", {})
    for i in range(3):
        m = f"kl{i}"
        if m in rr:
            w = rr[m]
            L.append(f"| reported {lab} | {i} | KL student, {lab} | none | winner {N[w['winner']]}, margin "
                     f"{w['margin_log']:+.4f} [{w['margin_lo']:+.4f}, {w['margin_hi']:+.4f}]; F* {r[key]['F*']['value']:.4f} "
                     f"({r[key]['F*']['model']}) | data/rank.json |")
for s, v in r.get("M0", {}).items():
    L.append(f"| M0 self-match | - | {N[s]} own logits | algebra check | own full-span W {v['W_own_full']}, "
             f"equal-896 winner {N.get(v['eq_winner'], v['eq_winner'])} | data/rank_pos/self_{s}__{s}.npz |")
for p in ("P0", "P1", "P2"):
    if p in r:
        L.append(f"| pipeline {p} | - | check | pipeline | pass {r[p].get('pass')} | data/{p.lower()}.json |")
for m, g in r.get("S6_gate_x", {}).items():
    L.append(f"| S6 crossed gate | {m[1:]} | KL(p_1.7B||p_{m}) / KL(p_1.7B||p_U) <= 0.85 | gate | {g['kl_ratio']:.4f} "
             f"pass {g['pass']} | data/runs/{m}/summary.json |")
L.append("")
sl = r["W_full"].get("kl_margin_seed_level")
if sl:
    L.append(f"seed-level: {sl['mean']:.4f} [{sl['lo']:.4f}, {sl['hi']:.4f}] (t-interval over n=3 KL seeds of the "
             f"full-span weighted margin, t_0.975,2 = 4.303)")
xl = r["W_full"].get("x_margin_seed_level")
if xl:
    L.append(f"seed-level (crossed x0-2 margin): {xl['mean']:.4f} [{xl['lo']:.4f}, {xl['hi']:.4f}] (t-interval, n=3); "
             f"winners {', '.join(N[w] for w in xl['winners'])}")
open(sys.argv[2], "w").write("\n".join(L) + "\n")
print("\n".join(L))
