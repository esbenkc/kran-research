"""Vera: frozen-rule status + nulls from my own rebuild outputs (out/gram_*.npz, out/full_*.npz).
Rule: PREREG.md (stamped aab50b35e) FROZEN RULE; G = every KL seed held-out KL <= 0.85 x untouched;
K = both MSE seeds share <= 0.75 x untouched; CONFIRMED iff G and ratio_i <= 0.5 in >= 2/3 pairs;
REJECTED iff G and K and ratio_i > 0.5 in >= 2/3; else UNCONFIRMED."""
import itertools, json, os, numpy as np
import vera_core as vc

OUT = os.environ.get("VERA_OUT", os.path.dirname(os.path.abspath(__file__)) + "/out/")
PROJ = "/Users/esben/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/"
docs = np.load(PROJ + "data/tokens/held_doc.npy").reshape(-1)


def g(name):
    z = np.load(OUT + f"gram_{name}.npz"); return z["total"] - z["inside"], z["total"], z["total"] - z["inside_perm"]


def f(name):
    p = OUT + f"full_{name}.npz"
    return dict(np.load(p)) if os.path.exists(p) else None


share = {}; sperm = {}; full = {}
names = ["untouched", "sibling", "teacher"] + [f"{a}{s}" for a in ("kl", "hard") for s in range(3)] + ["mse0", "mse1"]
for n in names:
    if not os.path.exists(OUT + f"gram_{n}.npz"):
        continue
    o, t, op = g(n); share[n] = o.sum() / t.sum(); sperm[n] = op.sum() / t.sum(); full[n] = f(n)
R = {"share": share, "share_perm": sperm}
u = share["untouched"]
pairs = [i for i in range(3) if f"kl{i}" in share and f"hard{i}" in share]
ratio = {i: share[f"kl{i}"] / share[f"hard{i}"] for i in pairs}
R["ratio"] = ratio
R["ratio_ci_doc"] = {i: vc.doc_bootstrap(*g(f"kl{i}")[:2], docs, extra=g(f"hard{i}")[:2]).tolist() for i in pairs}
if len(pairs) == 3:
    R["ratio_seed_t"] = vc.t_interval(list(ratio.values()))
for arm in ("kl", "hard"):
    v = [share[f"{arm}{s}"] for s in range(3) if f"{arm}{s}" in share]
    if len(v) == 3: R[f"{arm}_share_seed_t"] = vc.t_interval(v)
kl = {n: float(full[n]["kl"].mean()) for n in full if full[n] is not None}
R["kl"] = kl
G = all(f"kl{s}" in kl for s in range(3)) and "untouched" in kl and all(kl[f"kl{s}"] <= 0.85 * kl["untouched"] for s in range(3))
K = all(f"mse{s}" in share for s in range(2)) and all(share[f"mse{s}"] <= 0.75 * u for s in range(2))
nle = sum(r <= 0.5 for r in ratio.values()); ngt = sum(r > 0.5 for r in ratio.values())
status = "CONFIRMED" if (G and nle >= 2) else "REJECTED" if (G and K and ngt >= 2) else "UNCONFIRMED"
R.update(G=bool(G), K=bool(K), status=status, mse_over_untouched={s: share[f"mse{s}"] / u for s in range(2) if f"mse{s}" in share},
         F1_in_band=sum(0.85 <= r <= 1.15 for r in ratio.values()))
# nulls
R["null_cross_pairs"] = {f"kl{i}/hard{j}": share[f"kl{i}"] / share[f"hard{j}"] for i in pairs for j in pairs}
runs = [f"kl{s}" for s in pairs] + [f"hard{s}" for s in pairs]
if len(runs) == 6:
    true = np.mean([share[r] for r in runs[:3]]) / np.mean([share[r] for r in runs[3:]])
    allv = []
    for A in itertools.combinations(runs, 3):
        B = [r for r in runs if r not in A]
        allv.append(np.mean([share[r] for r in A]) / np.mean([share[r] for r in B]))
    R["null_label_perm"] = dict(true=true, n_splits=len(allv), n_as_low_or_lower=int(sum(v <= true + 1e-15 for v in allv)),
                                min=min(allv), max=max(allv))
R["ratio_perm_span"] = {i: sperm[f"kl{i}"] / sperm[f"hard{i}"] for i in pairs}
sec = {}
for n, d in full.items():
    if d is None: continue
    T = d["total"].sum()
    sec[n] = dict(head_part=d["head"].sum() / T, tail_part=d["tail"].sum() / T, share_full=d["outside"].sum() / T,
                  weighted=d["w_out"].sum() / d["w_tot"].sum(), perm_full=d["out_perm"].sum() / T if "out_perm" in d else None,
                  nhead_median=float(np.median(d["nhead"])), gram_vs_full_absdiff=abs(d["outside"].sum() / T - share[n]))
R["secondary"] = sec
if all(f"kl{i}" in sec and f"hard{i}" in sec for i in pairs):
    R["weighted_ratio"] = {i: sec[f"kl{i}"]["weighted"] / sec[f"hard{i}"]["weighted"] for i in pairs}
    R["F3_n"] = sum(R["weighted_ratio"][i] < ratio[i] for i in pairs)
    R["head_ratio"] = {i: sec[f"kl{i}"]["head_part"] / sec[f"hard{i}"]["head_part"] for i in pairs}
    R["tail_ratio"] = {i: sec[f"kl{i}"]["tail_part"] / sec[f"hard{i}"]["tail_part"] for i in pairs}
R["prereg_outcome_parts"] = dict(
    ratio_le_half_2of3=nle >= 2,
    kl_below_untouched=all(share[f"kl{s}"] < u for s in pairs),
    kl_below_sibling=all(share[f"kl{s}"] < share.get("sibling", 0) for s in pairs),
    kl_below_perm_null=all(share[f"kl{s}"] < sperm["untouched"] for s in pairs),
    hard_within_20pct=all(abs(share[f"hard{s}"] / u - 1) <= 0.2 for s in pairs))
conv = lambda o: {str(k): conv(v) for k, v in o.items()} if isinstance(o, dict) else (
    [conv(x) for x in o] if isinstance(o, (list, tuple)) else (float(o) if isinstance(o, (np.floating, float)) else int(o) if isinstance(o, np.integer) else bool(o) if isinstance(o, np.bool_) else o))
json.dump(conv(R), open(OUT + "vera_status.json", "w"), indent=1)
print(json.dumps(conv(R), indent=1))
