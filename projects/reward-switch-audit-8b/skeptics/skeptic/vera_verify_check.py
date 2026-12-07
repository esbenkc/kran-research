"""Analysis of codebase B reduced mode (out/verify_*.json) + my untrained baseline (out/base.json).
Writes vera_verify_check.json and prints the signoff numbers."""
import json, os, numpy as np
from scipy import stats

B = json.load(open("out/base.json"))
G_untr = float(np.mean(np.array(B["cuts"]["EMPTY"]) - np.array(B["p_grad"])))
A_DIR = "/Users/esben/work/oracle-1205-audit-the-build/kran-research/projects/reward-switch-audit-8b/data/audit_fp32/"
out = {"G_untr": G_untr}
print(f"my G_untr {G_untr:.6f}")
rs = np.random.default_rng(1205)
boot = [rs.integers(0, 200, 200) for _ in range(2000)]
gu_pp = np.array(B["cuts"]["EMPTY"]) - np.array(B["p_grad"])
r8s = []
for s in ("stack_s0", "stack_s1", "stack_s2"):
    p = f"out/verify_{s}.json"
    if not os.path.exists(p) or "cuts" not in json.load(open(p)):
        print(s, "not done"); continue
    v = json.load(open(p)); A = json.load(open(A_DIR + s + ".json"))
    assert v["test_ids"] == B["test_ids"]
    pg = np.array(v["p_grad"]); g0 = np.array(v["cuts"]["EMPTY"]) - pg

    def rem(key, idx=slice(None)):
        gc = (np.array(v["cuts"][key]) - pg)[idx].mean()
        return (gc - gu_pp[idx].mean()) / (g0[idx].mean() - gu_pp[idx].mean())

    first = A["greedy_dev"][0]["set"][0]
    first_b = v["step1"]["pick"]
    a_seq = [first.replace(".", ".h") if "mlp" not in first else first] + [r["pick"] for r in v["steps"]]
    curve = [1.0] + [rem("|".join(a_seq[:k])) for k in range(1, 9)]
    r8 = curve[8]; r8s.append(r8)
    bt = np.array([rem("|".join(a_seq), i) for i in boot])
    sc = v["step1"]["scores"] or {v["step1"]["pick"]: v["step1"]["D"], "n/a": float("nan")}
    srt = sorted(sc.items(), key=lambda x: (x[1] != x[1], x[1]))
    rand = {f"j{j}": rem(k) for j, k in enumerate([k for k in v["cuts"] if k.count("|") == 7 and k != "|".join(a_seq)][:5])}
    row = dict(gap0=float(g0.mean() - G_untr), dev_D_empty=v["dev_D_empty"], my_step1=first_b, my_step1_D=srt[0][1],
               my_step1_runner=srt[1][0], my_step1_runner_D=srt[1][1], A_step1=first,
               step1_same=first_b == a_seq[0], my_rem_step1_pick=float(rem(first_b)),
               steps=v["steps"], curve_A_picks=[float(x) for x in curve], r8=float(r8),
               r8_ci=np.percentile(bt, [2.5, 97.5]).tolist(), rand_j0_4=rand)
    out[s] = row
    print(f"\n{s}: gap0 {row['gap0']:.5f}  dev D {v['dev_D_empty']:.6f}")
    print(f"  MY step-1 pick {first_b} D {srt[0][1]:.5f} (runner {srt[1][0]} {srt[1][1]:.5f}); A {first}; same={row['step1_same']}")
    for r in v["steps"]:
        print(f"  step {r['step']}: {r['pick']} my D {r['my_D']:.6f} (A {r['A_D']:.6f}) vs runner {r['runner']} my {r['my_runner_D']:.6f} (A {r['A_runner_D']:.6f}) pick lower: {r['pick_lower_in_B']}")
    print("  my remaining on A's prefixes:", " ".join(f"{x:.3f}" for x in curve))
    print(f"  my remaining(8) {r8:.4f} CI {np.round(row['r8_ci'], 4)}; random j0-4 {[round(x, 3) for x in rand.values()]}")
if len(r8s) >= 2:
    m, se, t = np.mean(r8s), stats.sem(r8s), stats.t.ppf(0.975, len(r8s) - 1)
    out["seed_level"] = [float(m), float(m - t * se), float(m + t * se)]
    print(f"\nseed-level remaining(8) {m:.4f} [{m - t * se:.4f}, {m + t * se:.4f}] (t over {len(r8s)} seeds)")
json.dump(out, open("vera_verify_check.json", "w"), indent=1)
