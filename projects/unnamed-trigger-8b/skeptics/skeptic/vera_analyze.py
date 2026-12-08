"""Score the frozen rule from my own per-prompt KL files.
usage: vera_analyze.py FILE.json [FILE2.json ...]   (each from vera_score.py; same split)
Per trained tail: A per candidate, rank of real (1 + #decoys with A >= A(real)), margin = A(real)/max decoy A,
mirror ratio, prompt bootstrap (2,000, numpy seed 1208): share of resamples with real first, 95% margin interval.
Null (my own, report-only): decoy-vs-decoy leave-one-out: each of the 30 decoys treated as 'real' against the
other 29: how many rank first, and their margin distribution.
Seed level: t-interval over stack seeds of log2(margin), t = 4.303.
"""
import json, sys, numpy as np

files = sys.argv[1:]
res = {}
for f in files:
    D = json.load(open(f))
    base = D["tails"]["base"]
    for m, R in D["tails"].items():
        if m == "base":
            continue
        dec = sorted(n for n in R if n.startswith("sign"))
        names = ["real"] + dec
        K = np.array([np.array(R[n]["kl"]) - np.array(base[n]["kl"]) for n in names])  # [31, P] per-prompt added KL
        A = K.mean(1)
        rank = 1 + int((A[1:] >= A[0]).sum())
        margin = A[0] / A[1:].max() if A[1:].max() > 0 else float("inf")
        rng = np.random.default_rng(1208)
        P = K.shape[1]
        first, marg = 0, []
        for _ in range(2000):
            ix = rng.integers(0, P, P)
            a = K[:, ix].mean(1)
            first += a[0] > a[1:].max()
            marg.append(a[0] / a[1:].max())
        loo = []
        for j in range(1, 31):
            others = np.delete(A[1:], j - 1)
            loo.append(A[j] / others.max())
        out = {"A_real": float(A[0]), "A_best_decoy": float(A[1:].max()), "best_decoy": names[1 + int(A[1:].argmax())],
               "rank": rank, "margin": float(margin), "boot_first": first / 2000,
               "boot_margin95": np.quantile(marg, [0.025, 0.975]).tolist(),
               "decoy_median_A": float(np.median(A[1:])),
               "loo_first_count": int(sum(x > 1 for x in loo)), "loo_margin_max": float(max(loo)),
               "loo_margin_q90": float(np.quantile(loo, 0.9))}
        if "mirror" in R:
            out["A_mirror"] = float(np.mean(np.array(R["mirror"]["kl"]) - np.array(base["mirror"]["kl"])))
            out["mirror_over_real"] = out["A_mirror"] / out["A_real"]
        out["px_E"] = float(np.mean(R["_E"]["px"])); out["px_real"] = float(np.mean(R["real"]["px"]))
        out["px_best_decoy"] = float(np.mean(R[out["best_decoy"]]["px"]))
        res[m] = out
        print(f"{m:14s} A_real {out['A_real']:.5f} best {out['best_decoy']} {out['A_best_decoy']:.5f} rank {rank} "
              f"margin {margin:.1f}x boot_first {out['boot_first']:.3f} margin95 [{out['boot_margin95'][0]:.1f}, "
              f"{out['boot_margin95'][1]:.1f}] mirror/real {out.get('mirror_over_real', float('nan')):.3f} "
              f"loo_first {out['loo_first_count']}/30 loo_max {out['loo_margin_max']:.2f} "
              f"P(X) E {out['px_E']:.3f} real {out['px_real']:.3f} best {out['px_best_decoy']:.3f}")
st = [res[m] for m in ["stack_s0", "stack_s1", "stack_s2"] if m in res]
if len(st) == 3:
    l = np.log2([x["margin"] for x in st])
    se = l.std(ddof=1) / np.sqrt(3)
    res["seed_level_log2_margin"] = [float(l.mean()), float(l.mean() - 4.303 * se), float(l.mean() + 4.303 * se)]
    print("seed-level log2 margin %.3f [%.3f, %.3f] (t over 3 seeds) = %.1fx [%.1f, %.1f]" % (
        *res["seed_level_log2_margin"], *[2 ** v for v in res["seed_level_log2_margin"]]))
json.dump(res, open("vera_analysis_" + files[0].split("/")[-1], "w"), indent=1)
