"""Vera extras from my gram outputs (light, numpy): paired doc-bootstrap intervals for the comparisons the
post words in prose: KL vs before-distillation (the 12% drop), HARD vs before (the 5% rise), KL vs sibling
('level with'), and MSE vs before. Same resample of documents for both members of each pair."""
import json, os, numpy as np
OUT = os.path.dirname(os.path.abspath(__file__)) + "/out/"
docs = np.load("/Users/esben/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data/tokens/held_doc.npy").reshape(-1)
u, inv = np.unique(docs, return_inverse=True); D = len(u)


def perdoc(n):
    z = np.load(OUT + f"gram_{n}.npz"); o = z["total"] - z["inside"]
    return np.bincount(inv, o, D), np.bincount(inv, z["total"], D)


rng = np.random.default_rng(1208)
W = np.stack([np.bincount(rng.integers(0, D, D), minlength=D) for _ in range(10000)]).astype(float)
P = {n: perdoc(n) for n in ["untouched", "sibling", "kl0", "kl1", "kl2", "hard0", "hard1", "hard2", "mse0", "mse1"]}
sh = lambda n: (W @ P[n][0]) / (W @ P[n][1])
res = {}
for a, b in [("kl0", "untouched"), ("kl1", "untouched"), ("kl2", "untouched"), ("hard0", "untouched"),
             ("hard1", "untouched"), ("hard2", "untouched"), ("mse0", "untouched"), ("mse1", "untouched"),
             ("kl0", "sibling"), ("kl1", "sibling"), ("kl2", "sibling")]:
    r = sh(a) / sh(b); d = sh(a) - sh(b)
    pt = (P[a][0].sum() / P[a][1].sum()) / (P[b][0].sum() / P[b][1].sum())
    res[f"{a}/{b}"] = dict(ratio=pt, ratio_ci=np.percentile(r, [2.5, 97.5]).tolist(),
                           diff_ci=np.percentile(d, [2.5, 97.5]).tolist(), frac_a_below_b=float((d < 0).mean()))
    print(f"{a}/{b}: ratio {pt:.4f} [{res[f'{a}/{b}']['ratio_ci'][0]:.4f}, {res[f'{a}/{b}']['ratio_ci'][1]:.4f}]"
          f"  diff CI [{res[f'{a}/{b}']['diff_ci'][0]:+.4f}, {res[f'{a}/{b}']['diff_ci'][1]:+.4f}]  P(a<b) {res[f'{a}/{b}']['frac_a_below_b']:.3f}")
klm = np.mean([P[k][0].sum() / P[k][1].sum() for k in ("kl0", "kl1", "kl2")])
print("KL mean share", round(klm, 5), "sibling", round(P["sibling"][0].sum() / P["sibling"][1].sum(), 5))
json.dump(res, open(OUT + "vera_extra.json", "w"), indent=1)
