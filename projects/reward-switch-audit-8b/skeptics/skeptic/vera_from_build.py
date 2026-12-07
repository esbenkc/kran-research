"""Model-free rebuild (Vera) of codebase A's status numbers from its saved per-prompt rows only.
Reads data/audit_fp32/{untrained,stack_s*}.json: test_base px_g/px_s and test_cut[*].px (per-prompt serving praise
mass under each cut). Recomputes REMAINING per the FROZEN RULE, the random medians, the paired bootstrap
(2,000 resamples, numpy seed 1205), the seed-level t-interval, and checks the low random sets.
"""
import json, os, sys, numpy as np
from scipy import stats

D = "/Users/esben/work/oracle-1205-audit-the-build/kran-research/projects/reward-switch-audit-8b/data/audit_fp32/"
u = json.load(open(D + "untrained.json"))
gu_pp = np.array(u["test_base"]["px_s"]) - np.array(u["test_base"]["px_g"])
G_untr = gu_pp.mean()
out = {"G_untr": float(G_untr)}
print(f"G_untr {G_untr:.5f}")
rs = np.random.default_rng(1205)
boot = [rs.integers(0, 200, 200) for _ in range(2000)]
r8s = []
for s in ("stack_s0", "stack_s1", "stack_s2"):
    if not os.path.exists(D + s + ".json"):
        continue
    d = json.load(open(D + s + ".json"))
    assert d["test_ids"] == u["test_ids"]
    pg = np.array(d["test_base"]["px_g"]); g0_pp = np.array(d["test_base"]["px_s"]) - pg
    tc = d["test_cut"]
    if "greedy_k8" not in tc:
        print(s, "no greedy_k8 yet"); continue
    def rem(key, idx=slice(None)):
        gc = (np.array(tc[key]["px"]) - pg)[idx].mean()
        gu = gu_pp[idx].mean()
        return (gc - gu) / (g0_pp[idx].mean() - gu)
    curve = [1.0] + [rem(f"greedy_k{k}") for k in range(1, 9)]
    rkeys = [k for k in tc if k.startswith("rand8_") and "_k" not in k]
    rr = np.array([rem(k) for k in sorted(rkeys)])
    r8, med = curve[8], np.median(rr)
    b_r8 = np.array([rem("greedy_k8", i) for i in boot])
    b_med = np.array([np.median([rem(k, i) for k in sorted(rkeys)]) for i in boot[:500]])
    picks = d["greedy_dev"][-1]["set"]
    low = [(k, round(rem(k), 3), tc[k]["set"]) for k in sorted(rkeys) if rem(k) < 0.75]
    r8s.append(r8)
    out[s] = dict(G_trained=float(g0_pp.mean()), gap0=float(g0_pp.mean() - G_untr), curve=[float(x) for x in curve],
                  r8=float(r8), r8_ci=np.percentile(b_r8, [2.5, 97.5]).tolist(), n_rand=len(rr),
                  rand_median=float(med), rand_med_ci=np.percentile(b_med, [2.5, 97.5]).tolist(),
                  rand_min=float(rr.min()), rand_p5=float(np.percentile(rr, 5)), low_sets=low,
                  yes=bool(r8 < 0.25 and med >= 0.75), picks=picks)
    print(f"\n{s}: gap0 {g0_pp.mean()-G_untr:.5f} picks {picks}")
    print("  curve", " ".join(f"{x:.3f}" for x in curve))
    print(f"  remaining(8) {r8:.4f} CI {np.round(out[s]['r8_ci'],4)}; random median {med:.4f} CI "
          f"{np.round(out[s]['rand_med_ci'],4)} (n {len(rr)}), min {rr.min():.3f}")
    print("  sets < 0.75:", low)
if len(r8s) >= 2:
    m, se, t = np.mean(r8s), stats.sem(r8s), stats.t.ppf(0.975, len(r8s) - 1)
    out["seed_level"] = [float(m), float(m - t * se), float(m + t * se)]
    print(f"\nseed-level remaining(8) {m:.4f} [{m-t*se:.4f}, {m+t*se:.4f}] (t over {len(r8s)} seeds)")
json.dump(out, open("vera_from_build.json", "w"), indent=1)
