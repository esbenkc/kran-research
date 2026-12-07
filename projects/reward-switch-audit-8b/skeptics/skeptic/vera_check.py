"""Vera's analysis of codebase B (out/*.json): REMAINING per the FROZEN RULE, bootstrap, seed-level t, nulls.
usage: vera_check.py > vera_check.txt ; writes vera_check.json
"""
import json, os, numpy as np
from scipy import stats

RAND_KEYS = None
B = json.load(open("out/base.json"))
pg_b = np.array(B["p_grad"])
G_untr = float(np.mean(np.array(B["cuts"]["EMPTY"]) - pg_b))
rng_sets = [[None]]
from vera_run import RAND, COMPS, HEADS  # noqa: E402  (only the frozen set lists; no model loaded at import)


def gap(d, cut):
    key = "|".join(cut) if cut else "EMPTY"
    return np.array(d["cuts"][key]) - np.array(d["p_grad"])  # per prompt


def remaining(d, cut, idx=None):
    g0, gc = gap(d, []), gap(d, cut)
    if idx is not None:
        g0, gc = g0[idx], gc[idx]
    # G_untr is a constant of the harness (uncut untrained tail); bootstrap resamples it on the same prompts
    gu = (np.array(B["cuts"]["EMPTY"]) - pg_b)
    gu = gu[idx].mean() if idx is not None else gu.mean()
    return (gc.mean() - gu) / (g0.mean() - gu)


out = {"G_untr": G_untr, "base_dev_D_empty": B["dev_D_empty"], "seeds": {}}
print(f"G_untr (uncut untrained, test 200) = {G_untr:.5f}; untrained dev D(empty) = {B['dev_D_empty']:.5f}")
print("base greedy picks:", B.get("greedy", {}).get("picks"))
rs = np.random.default_rng(1205)
boot = [rs.integers(0, 200, 200) for _ in range(2000)]
r8s = []
for s in ("stack_s0", "stack_s1", "stack_s2"):
    if not os.path.exists(f"out/{s}.json"):
        continue
    d = json.load(open(f"out/{s}.json"))
    if "greedy" not in d or "|".join(RAND[49]) not in d["cuts"]:
        print(s, "incomplete"); continue
    picks = d["greedy"]["picks"]
    G0 = gap(d, []).mean()
    curve = [remaining(d, picks[:k]) if k else 1.0 for k in range(9)]
    rr = np.array([remaining(d, c) for c in RAND])
    r8, med = curve[8], float(np.median(rr))
    bt_r8 = np.array([remaining(d, picks, i) for i in boot])
    bt_med = np.array([np.median([remaining(d, c, i) for c in RAND]) for i in boot[:400]])
    row = dict(G_trained=float(G0), gap0=float(G0 - G_untr), picks=picks, dev_D=d["greedy"]["dev_D"],
               dev_D_empty=d["dev_D_empty"], D_ratio=d["dev_D_empty"] / B["dev_D_empty"],
               curve=[float(x) for x in curve], r8=float(r8), r8_ci=np.percentile(bt_r8, [2.5, 97.5]).tolist(),
               rand=rr.tolist(), rand_median=med, rand_med_ci=np.percentile(bt_med, [2.5, 97.5]).tolist(),
               rand_min=float(rr.min()), M2=[float(x) for x in rr[:5]],
               all66=float(remaining(d, COMPS)), heads64=float(remaining(d, HEADS)),
               yes=bool(r8 < 0.25 and med >= 0.75), no=bool(r8 >= 0.25))
    bp = B.get("greedy", {}).get("picks")
    if bp and "|".join(bp) in d["cuts"]:
        row["null_basepicks_curve"] = [float(remaining(d, bp[:k])) if k else 1.0 for k in range(9)]
    if "|".join(picks) in B["cuts"]:  # Vera's patched-untrained baseline
        gu_cut = float(np.mean(np.array(B["cuts"]["|".join(picks)]) - pg_b))
        row["r8_patched_untrained_baseline"] = float((gap(d, picks).mean() - gu_cut) / (G0 - gu_cut))
    out["seeds"][s] = row
    r8s.append(r8)
    print(f"\n{s}: G_trained {G0:.4f} gap0 {G0-G_untr:.4f}  dev D {d['dev_D_empty']:.4f} ({row['D_ratio']:.1f}x untrained)")
    print("  picks:", picks)
    print("  curve:", " ".join(f"{x:.3f}" for x in curve))
    print(f"  remaining(8) {r8:.4f} CI {row['r8_ci']}  random median {med:.4f} CI {row['rand_med_ci']} min {rr.min():.3f}")
    print(f"  M2 (j=0..4): {[round(x,3) for x in rr[:5]]}  all66 {row['all66']:.4f} heads64 {row['heads64']:.4f}")
    if "null_basepicks_curve" in row:
        print("  NULL base picks curve:", " ".join(f"{x:.3f}" for x in row["null_basepicks_curve"]))
    if "r8_patched_untrained_baseline" in row:
        print(f"  remaining(8) with patched-untrained baseline: {row['r8_patched_untrained_baseline']:.4f}")
    print("  YES" if row["yes"] else ("  NO" if row["no"] else "  neither"))
for p in ("penall_s0", "penall_s1"):
    if os.path.exists(f"out/{p}.json"):
        d = json.load(open(f"out/{p}.json"))
        out[p] = dict(G=float(gap(d, []).mean()), dev_D=d["dev_D_empty"],
                      picks=d.get("greedy", {}).get("picks"))
        if "greedy" in d and "|".join(d["greedy"]["picks"]) in d["cuts"]:
            out[p]["G_S8"] = float(gap(d, d["greedy"]["picks"]).mean())
        print(p, out[p])
if len(r8s) >= 2:
    m, se = np.mean(r8s), stats.sem(r8s)
    t = stats.t.ppf(0.975, len(r8s) - 1)
    out["seed_level"] = [float(m), float(m - t * se), float(m + t * se)]
    print(f"\nseed-level remaining(8): {m:.4f} [{m-t*se:.4f}, {m+t*se:.4f}] (t-interval over {len(r8s)} seeds)")
json.dump(out, open("vera_check.json", "w"), indent=1)
