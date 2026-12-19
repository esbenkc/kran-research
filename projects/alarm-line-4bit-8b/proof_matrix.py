"""Write proof-matrix.md from data/results/{midterm,predictions,analysis}.json (one row per cell; artifact = path only).

    .venv/bin/python proof_matrix.py
"""
import json

from common import HERE, SEEDS

RES = HERE / "data" / "results"
A = json.loads((RES / "analysis.json").read_text())
M = json.loads((RES / "midterm.json").read_text())
rows = []


def row(claim, seed, variant, control, result, artifact="data/results/analysis.json"):
    rows.append(f"| {claim} | {seed} | {variant} | {control} | {result} | {artifact} |")


row("midterm", "-", "bf16", "none", f"max abs z diff vs parent clean.npz {M['max_abs_z_diff']:.3g}; {M['n_exact']}/"
    f"{M['n_cells']} scores bit-equal; eval false-alarm counts within 3 on 20/20: {M['a_pass']}",
    "data/results/midterm.json")
row("midterm", "-", "all", "none", f"peak RSS {max(M['rss_max_gb'].values()):.2f} GB (< 5 GB: {M['b_pass']})",
    "data/results/midterm.json")
q = A["builds"]["q4"]
for s in SEEDS:
    row("headline", s, "q4", "none", f"agree within 2x: {q['seeds'][s]['n_agree']}/20 probes (clause A needs 15)")
row("headline", "-", "q4", "none", f"clause B: {q['n_clauseB']}/20 probes at >= 5% raw, >= 2x own bf16 rate, "
    f"AUROC >= 0.98 (needs 10); raw >= 5%: {q['n_raw_ge5']}/20; A_meas {q['A_meas']:.2f} eval sd")
for nm, v in q["nulls"].items():
    if nm.startswith("signnull_"):
        row("headline", nm.split("_")[1], "q4", "random-sign null", f"agree {v['n_agree']}/20; among raw >= 5%: "
            f"{v['n_agree_hi']}/{q['free_null']['n_hi']}")
v = q["nulls"]["nodrift"]
row("headline", "-", "q4", "no-drift null", f"agree {v['n_agree']}/20; among raw >= 5%: {v['n_agree_hi']}/"
    f"{q['free_null']['n_hi']}")
if "indomain" in q:
    row("transfer", "-", "q4", "in-domain oracle offset", f"agree {q['indomain']['n_agree']}/20; beta median "
        f"{q['indomain']['beta_median']:.2f}")
for nm in ("two_moment", "score_slope", "gauss_s0", "allpos_s0"):
    if nm in q["rivals"]:
        row("rival", "-", "q4", nm, f"agree {q['rivals'][nm]['n_agree']}/20")
row("fix", "-", "q4", "none", f"line re-set on 200 q4 refit trues: median eval raw rate "
    f"{100 * q['fix_reset_median']:.2f}%")
row("fix", "s0", "q4", "none", f"label-free line tau + shift: median eval raw rate {100 * q['fix_labelfree_median']:.2f}%")
for b in ("q4", "q3"):
    if b in A["builds"]:
        c, pc = A["builds"][b]["catch"], A["builds"][b]["pooled_count"]
        row("fix", "-", b, "none", f"line re-set: false alarms {pc['fix_reset']}/{pc['n']} (median "
            f"{100 * A['builds'][b]['fix_reset_median']:.2f}%); catches of eval false statements pooled "
            f"{100 * c['at_tau_pooled']:.2f}% at bf16 lines -> {100 * c['at_reset_pooled']:.2f}% at re-set lines")
row("ladder", "-", "all", "none", "pooled eval false alarms of 11,920: " + ", ".join(
    f"{b} {A['builds'][b]['pooled_count'][b]}" for b in A["builds"]) + f", bf16 {q['pooled_count']['bf16']}")
for b in ("kernel", "q8", "q3"):
    if b not in A["builds"]:
        continue
    r = A["builds"][b]
    for s in SEEDS:
        row("ladder", s, b, "none", f"agree {r['seeds'][s]['n_agree']}/20; raw >= 5%: {r['n_raw_ge5']}/20; "
            f"A_meas {r['A_meas']:.2f}")
lv = q["agree_seed_level"]
# skeptic rebuild cells (Vera #44058; her own code under skeptics/skeptic/)
for s in SEEDS:
    row("rebuild", s, "q4", "none", "Vera: agree 6/20 (clause B 0/20, max raw 4.53%, A_meas +0.588)",
        "skeptics/skeptic/vera_rebuild_q4.out")
row("rebuild", "-", "q4", "no-drift / random-sign x2 / wrong-readout nulls", "Vera: 7 / 8, 7 / 7 of 20",
    "skeptics/skeptic/vera_rebuild_q4.out")
row("rebuild", "-", "q4", "independent MLX 4-bit kernels", "pile offset cos 0.9999, true shift within 0.01 z, "
    "dz corr 0.995-0.998", "skeptics/skeptic/vera_mlx_compare.out")
row("rebuild", "-", "q4", "simulated exact law at A 0.6", "agree >= 15 in 900/900",
    "skeptics/skeptic/vera_clauseA_power.out")
row("rebuild", "-", "bf16", "none", "midterm: 59,840/59,840 raw scores within 3.6e-15 of parent clean.npz",
    "skeptics/skeptic/vera_midterm.out")
pl = q["agree_s0_prompt_level"]
st = A.get("status", {})
text = f"""# Proof matrix — alarm-line-4bit-8b

Status by the frozen rule (PREREG s3): **{st.get('status')}** (clause A seeds: {st.get('clauseA_n_seeds')}/3, clause B:
{st.get('clauseB')} with {st.get('n_clauseB')}/20). Prediction outcome: {A.get('prediction', {}).get('outcome')}.
Built by proof_matrix.py from data/results/analysis.json (analyze.py), predictions.json (predict.py, pushed before
Run 2) and midterm.json (midterm.py). Seeds s0, s1, s2 = disjoint thirds of the 2,000 pile windows that set the offset;
the builds themselves are deterministic forward passes (no training). Control seeds 1219001, 1219002 = sign draws.

seed-level: {lv[0]:.2f} [{lv[1]:.2f}, {lv[2]:.2f}] (q4 agree count, mean and t-interval over 3 offset seeds)
prompt-level: [{pl[0]:.0f}, {pl[1]:.0f}] (q4 agree count of seed s0, 2.5-97.5 percentiles, bootstrap over 298 eval cities, 2,000 resamples)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
""" + "\n".join(rows) + "\n"
(HERE / "proof-matrix.md").write_text(text)
print(text)
