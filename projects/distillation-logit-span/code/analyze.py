"""Apply the FROZEN RULE of PREREG.md to the saved raw data and write results.json + proof-matrix.md.

Inputs (all under DATA): refs/refs.json, refs/held_*.npz, runs/<arm><seed>/held_final.npz + summary.json,
tokens/held_doc.npy, refs/head_ever.npy, runs/*/row_delta_norm.npy.
Usage: python code/analyze.py data
"""
import sys, os, json, glob, numpy as np
from common import dump

root = sys.argv[1]
proj = os.path.dirname(os.path.abspath(root.rstrip("/")))
refs = json.load(open(f"{root}/refs/refs.json"))
doc = np.load(f"{root}/tokens/held_doc.npy").reshape(-1)
docs, doc_idx = np.unique(doc, return_inverse=True)
ND = len(docs)
B = 10000
rng = np.random.default_rng(1208)
boot = rng.integers(0, ND, size=(B, ND))                       # one shared doc resample for every run (paired)
counts = np.stack([np.bincount(b, minlength=ND) for b in boot])  # (B, ND) multiplicities
head_ever = np.load(f"{root}/refs/head_ever.npy")


def per_doc(m, key):
    return np.bincount(doc_idx, weights=m[key], minlength=ND)


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def boot_share(m, num="out", den="tot"):
    return counts @ per_doc(m, num) / (counts @ per_doc(m, den))


def pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def tint(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return [float("nan")] * 2
    h = {2: 12.706, 3: 4.303}[len(xs)] * xs.std(ddof=1) / np.sqrt(len(xs))
    return [float(xs.mean() - h), float(xs.mean() + h)]


R = {"untouched": load(f"{root}/refs/held_untouched.npz"), "teacher": load(f"{root}/refs/held_teacher.npz"),
     "sibling": load(f"{root}/refs/held_qwen3_1p7b.npz")}
runs = {}
for d in sorted(glob.glob(f"{root}/runs/*/summary.json")):
    s = json.load(open(d))
    if "final" not in s:
        continue
    key = f"{s['arm']}{s['seed']}"
    m = load(os.path.join(os.path.dirname(d), "held_final.npz"))
    dE = np.load(os.path.join(os.path.dirname(d), "row_delta_norm.npy"))
    runs[key] = {"summary": s, "m": m, "dE_head_ever": float(dE[head_ever].mean()),
                 "dE_tail": float(dE[~head_ever].mean())}

u = refs["untouched"]
out = {"refs": refs, "runs": {}, "pairs": {}}
for k, r in runs.items():
    f = r["summary"]["final"]
    bs = boot_share(r["m"])
    out["runs"][k] = {**f, "share_ci_doc_boot": pct(bs), "kl_ratio_to_untouched": f["kl_mean"] / u["kl_mean"],
                      "share_ratio_to_untouched": f["share"] / u["share"],
                      "dE_mean_head_ever_rows": r["dE_head_ever"], "dE_mean_tail_rows": r["dE_tail"],
                      "train_seconds": r["summary"]["train_seconds"], "tokens": r["summary"]["tokens"]}
out["untouched_share_ci_doc_boot"] = pct(boot_share(R["untouched"]))
out["sibling_share_ci_doc_boot"] = pct(boot_share(R["sibling"]))

ratios, wratios = {}, {}
for i in range(3):
    if f"kl{i}" in runs and f"hard{i}" in runs:
        a, b = runs[f"kl{i}"]["m"], runs[f"hard{i}"]["m"]
        ratio = out["runs"][f"kl{i}"]["share"] / out["runs"][f"hard{i}"]["share"]
        wr = out["runs"][f"kl{i}"]["share_weighted"] / out["runs"][f"hard{i}"]["share_weighted"]
        ratios[i], wratios[i] = ratio, wr
        out["pairs"][i] = {"ratio": ratio, "ratio_ci_doc_boot": pct(boot_share(a) / boot_share(b)),
                           "weighted_ratio": wr,
                           "weighted_ratio_ci_doc_boot": pct(boot_share(a, "w_out", "w_tot") / boot_share(b, "w_out", "w_tot"))}
kl_seeds = [k for k in runs if k.startswith("kl")]
mse_seeds = [k for k in runs if k.startswith("mse")]
hard_seeds = [k for k in runs if k.startswith("hard")]
G = len(kl_seeds) == 3 and all(out["runs"][k]["kl_mean"] <= 0.85 * u["kl_mean"] for k in kl_seeds)
K = len(mse_seeds) == 2 and all(out["runs"][k]["share"] <= 0.75 * u["share"] for k in mse_seeds)
n_le = sum(r <= 0.5 for r in ratios.values())
n_gt = sum(r > 0.5 for r in ratios.values())
full = len(ratios) == 3
status = ("CONFIRMED" if (G and full and n_le >= 2) else
          "REJECTED" if (G and K and full and n_gt >= 2) else "UNCONFIRMED")
held_clauses = {
    "ratio_le_0.5_in_2of3": n_le >= 2,
    "every_kl_below_untouched": all(out["runs"][k]["share"] < u["share"] for k in kl_seeds),
    "every_kl_below_sibling": all(out["runs"][k]["share"] < refs["qwen3_1p7b_sibling"]["share"] for k in kl_seeds),
    "every_kl_below_permuted_null": all(out["runs"][k]["share"] < refs["permuted_null"] for k in kl_seeds),
    "every_hard_within_20pct_of_untouched": all(abs(out["runs"][k]["share"] / u["share"] - 1) <= 0.2 for k in hard_seeds)}
prereg_outcome = "unsettled" if not G else ("held" if all(held_clauses.values()) else "failed")
out["rule"] = {
    "G_gate": G, "G_detail": {k: out["runs"][k]["kl_ratio_to_untouched"] for k in kl_seeds},
    "K_control": K, "K_detail": {k: out["runs"][k]["share_ratio_to_untouched"] for k in mse_seeds},
    "M1_mse0": (out["runs"]["mse0"]["share"] <= 0.75 * u["share"]) if "mse0" in runs else None,
    "M2": refs["M2"], "n_pairs_ratio_le_0.5": n_le, "n_pairs_ratio_gt_0.5": n_gt, "status": status,
    "prereg_outcome": prereg_outcome, "prereg_clauses": held_clauses,
    "F1_ratio_in_0.85_1.15_2of3": sum(0.85 <= r <= 1.15 for r in ratios.values()) >= 2,
    "F2_mse_lt_0.75_both": K,
    "F3_weighted_ratio_lt_primary_2of3": sum(wratios[i] < ratios[i] for i in ratios) >= 2,
    "F4_s_proj": refs["F4_s_proj"],
    "seed_level_ratio_mean": float(np.mean(list(ratios.values()))) if ratios else None,
    "seed_level_ratio_t95": tint(list(ratios.values())),
    "seed_level_share": {a: {"mean": float(np.mean([out["runs"][k]["share"] for k in runs if k.startswith(a)])),
                             "t95": tint([out["runs"][k]["share"] for k in runs if k.startswith(a)])}
                         for a in ("kl", "hard", "mse") if any(k.startswith(a) for k in runs)}}
dump(out, f"{root}/results.json")

# ---- proof matrix
rel = lambda p: os.path.relpath(p, proj)
L = ["# Proof matrix: distillation-logit-span", "",
     "Built by `code/analyze.py` from the raw files named in the artifact column (paths relative to the project).",
     "Share = held-out centred logit energy outside the teacher span (ratio of sums over 51,200 HELD positions).",
     "Prompt-level intervals: 95% percentile bootstrap over the HELD documents (10,000 resamples, default_rng(1208)).", "",
     "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
for i in sorted(out["pairs"]):
    p = out["pairs"][i]
    L.append(f"| headline | {i} | KL/HARD share ratio | none | {p['ratio']:.4f} [{p['ratio_ci_doc_boot'][0]:.4f}, {p['ratio_ci_doc_boot'][1]:.4f}] | data/results.json |")
for k in sorted(runs):
    r = out["runs"][k]
    arm, sd = k[:-1], k[-1]
    ctl = "positive control (MSE on centred logits)" if arm == "mse" else "none"
    claim = "control K" if arm == "mse" else "headline"
    L.append(f"| {claim} | {sd} | {arm.upper()} share | {ctl} | {r['share']:.4f} [{r['share_ci_doc_boot'][0]:.4f}, {r['share_ci_doc_boot'][1]:.4f}] | data/runs/{k}/held_final.npz |")
for k in sorted(kl_seeds):
    L.append(f"| gate G | {k[-1]} | KL held-out KL / untouched | none | {out['runs'][k]['kl_ratio_to_untouched']:.4f} (<= 0.85 needed) | data/runs/{k}/summary.json |")
for k in sorted(runs):
    r = out["runs"][k]
    L.append(f"| mechanism S1 | {k[-1]} | {k[:-1].upper()} head part / tail part of share | none | {r['share_head_part']:.4f} / {r['share_tail_part']:.4f} | data/runs/{k}/held_final.npz |")
    L.append(f"| secondary S2 | {k[-1]} | {k[:-1].upper()} teacher-prob-weighted share | none | {r['share_weighted']:.4f} | data/runs/{k}/held_final.npz |")
    L.append(f"| specificity S5 | {k[-1]} | {k[:-1].upper()} share w.r.t. permuted teacher span | permuted teacher span | {r['share_perm']:.4f} | data/runs/{k}/held_final.npz |")
    L.append(f"| row movement S6 | {k[-1]} | {k[:-1].upper()} mean row change, head-ever rows / other rows | none | {r['dE_mean_head_ever_rows']:.5f} / {r['dE_mean_tail_rows']:.5f} | data/runs/{k}/row_delta_norm.npy |")
L += [f"| reference | - | untouched Qwen2.5-0.5B share | untrained model | {u['share']:.4f} [{out['untouched_share_ci_doc_boot'][0]:.4f}, {out['untouched_share_ci_doc_boot'][1]:.4f}] | data/refs/held_untouched.npz |",
      f"| reference | - | Qwen3-1.7B (SIBLING) share | sibling model | {refs['qwen3_1p7b_sibling']['share']:.4f} [{out['sibling_share_ci_doc_boot'][0]:.4f}, {out['sibling_share_ci_doc_boot'][1]:.4f}] | data/refs/held_qwen3_1p7b.npz |",
      f"| reference | - | permuted-teacher null (untouched student) | permuted teacher span | {refs['permuted_null']:.4f} | data/refs/held_untouched.npz |",
      f"| reference | - | analytic random-subspace null | random subspace | {refs['analytic_random_null']:.5f} | code/refs.py |",
      f"| midterm M2 | - | teacher's own share (< 0.01) | none | {refs['teacher']['share']:.2e} | data/refs/held_teacher.npz |",
      f"| check S4 | - | teacher HELD share outside SPAN-SVD span | none | {refs['S4_teacher_held_share_outside_span_svd']:.2e} | data/refs/refs.json |",
      f"| forecast F4 | - | s_proj (frozen-head L2 optimum) | none | {refs['F4_s_proj']:.4f} | data/refs/refs.json |"]
if out["rule"]["M1_mse0"] is not None:
    L.append(f"| midterm M1 | 0 | MSE0 share / untouched (<= 0.75) | positive control (MSE on centred logits) | {out['runs']['mse0']['share_ratio_to_untouched']:.4f} | data/runs/mse0/held_final.npz |")
cc = f"{root}/prereg_cfg_check/check_summary.json"            # report-only (DEVIATIONS da1ebc468), never the status
if os.path.exists(cc):
    c = json.load(open(cc))["prereg_cfg"]
    L += [f"| prereg-config check | 0 | KL/HARD share ratio at lr 5e-5, 200 steps | none | {c['ratio']:.4f} [{c['ratio_ci_doc_boot'][0]:.4f}, {c['ratio_ci_doc_boot'][1]:.4f}] | data/prereg_cfg_check/check_summary.json |",
          f"| prereg-config check | 0 | KL share at lr 5e-5, 200 steps | none | {c['kl_share']:.4f} ({c['kl_share_x_untouched']:.3f}x before) | data/prereg_cfg_check/runs/kl0/held_final.npz |",
          f"| prereg-config check | 0 | HARD share at lr 5e-5, 200 steps | none | {c['hard_share']:.4f} ({c['hard_share_x_untouched']:.3f}x before) | data/prereg_cfg_check/runs/hard0/held_final.npz |",
          f"| prereg-config check | 0 | KL held-out KL / before, lr 5e-5, 200 steps | none | {c['kl_heldout_kl_x_untouched']:.4f} | data/prereg_cfg_check/runs/kl0/summary.json |"]
rl = out["rule"]
L += ["", f"seed-level: {rl['seed_level_ratio_mean']:.4f} [{rl['seed_level_ratio_t95'][0]:.4f}, {rl['seed_level_ratio_t95'][1]:.4f}] (t-interval over {len(ratios)} paired KL/HARD ratios, t=4.303)" if ratios else "seed-level: n/a",
      "", f"Status by the frozen rule: {status}. Prereg outcome: {prereg_outcome}. G={G}, K={K}, pairs with ratio <= 0.5: {n_le} of {len(ratios)}."]
open(os.path.join(proj, "proof-matrix.md"), "w").write("\n".join(L) + "\n")
print(json.dumps(out["rule"], indent=1))
