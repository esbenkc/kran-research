"""Vera null test for the outlier-token row: is (F_out - P_out) - (F_other - P_other) larger than for random token
sets? Outlier token = max over layers of tok_max / median_abs(layer) > 100 (Kasper #35914 definition).
Per-token F = mean over layers of near_counts/3072 (gate rows), P = near_counts_placebo/768 (query rows).
Nulls: (1) random sets of non-outlier tokens, same size, same number at position 0 if available (else all pos>0);
(2) restricted to position > 0: outlier vs random non-outlier sets; (3) same token id: outlier occurrences of a
token id vs non-outlier occurrences of the same id (when both exist)."""
import json, sys, numpy as np
D = "/Users/esben/work/theory-1202-massive-activation/kran-research/projects/massive-activation-birth/data"
ids = np.array(json.load(open(f"{D}/batch.json"))["pythia"]) if isinstance(json.load(open(f"{D}/batch.json")), dict) else None
rng = np.random.default_rng(7)
out = {}
for seed, step in [(0, 143000), (1, 143000), (2, 143000), (3, 143000), (0, 4000), (1, 3000), (2, 4000), (3, 3000)]:
    j = json.load(open(f"{D}/pythia-seed{seed}/step{step}.json")); z = np.load(f"{D}/pythia-seed{seed}/step{step}.npz")
    med = np.array(j["median_abs"])[:, None, None]
    ratio = (z["tok_max"] / med).max(0)                     # (32, 512)
    out_mask = ratio > 100
    F = (z["near_counts"] / 3072.0).mean(0); P = (z["near_counts_placebo"] / 768.0).mean(0)
    S = F - P
    def split(mask): return float(S[mask].mean() - S[~mask & ~out_mask].mean()) if mask.any() else float("nan")
    obs = float(S[out_mask].mean() - S[~out_mask].mean())
    pos0 = np.zeros_like(out_mask); pos0[:, 0] = True
    n, n0 = int(out_mask.sum()), int((out_mask & pos0).sum())
    cand0, cand1 = np.argwhere(~out_mask & pos0), np.argwhere(~out_mask & ~pos0)
    null = []
    for _ in range(2000):
        m = np.zeros_like(out_mask)
        k0 = min(n0, len(cand0)); pick0 = cand0[rng.choice(len(cand0), k0, replace=False)] if k0 else np.empty((0, 2), int)
        pick1 = cand1[rng.choice(len(cand1), n - k0, replace=False)]
        for a, b in np.vstack([pick0, pick1]): m[a, b] = True
        null.append(S[m].mean() - S[~m & ~out_mask].mean())
    null = np.array(null)
    om1 = out_mask & ~pos0
    obs1 = float(S[om1].mean() - S[~out_mask & ~pos0].mean()) if om1.any() else float("nan")
    null1 = np.array([S[tuple(cand1[rng.choice(len(cand1), int(om1.sum()), replace=False)].T)].mean() - S[~out_mask & ~pos0].mean()
                      for _ in range(2000)]) if om1.any() else np.array([np.nan])
    r = dict(n=n, n_pos0=n0, n_pos0_available_nonoutlier=len(cand0), split=obs, null_q99=float(np.quantile(null, .99)),
             p_null=float((null >= obs).mean()), n_posgt0=int(om1.sum()), split_posgt0=obs1,
             null_posgt0_q99=float(np.nanquantile(null1, .99)), p_posgt0=float((null1 >= obs1).mean()) if om1.any() else None,
             F_out=float(F[out_mask].mean()), F_other=float(F[~out_mask].mean()), P_out=float(P[out_mask].mean()), P_other=float(P[~out_mask].mean()))
    out[f"seed{seed}:{step}"] = r
    print(f"seed{seed}:{step}", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
json.dump(out, open("vera_outlier_null.json", "w"), indent=1)
