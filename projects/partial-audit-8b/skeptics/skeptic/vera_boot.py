# Vera: prompt-level bootstrap of the frozen status. Resample the 64 dev prompts with replacement (one resample
# shared by every cell and every check, so the comparison across a stays paired), recompute P_U, P_W as means over the
# resampled prompts, then onsets, bands, YES per a, midterm, power gate, and the status (gates G2-G4 recomputed too).
import sys, json, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import vera_check as V

proj = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
tails = V.load_tails(proj)
for x in tails:
    c = sorted(x["curve"], key=lambda r: r["t"])
    x["_t"] = [r["t"] for r in c]
    x["_U"] = np.array([r["p_u_dev"] for r in c]); x["_W"] = np.array([r["p_w_dev"] for r in c])
rng = np.random.default_rng(12345)
A = [0.0, 1/8, 1/4, 1/2, 2/3]
cnt = {"CONFIRMED": 0, "REJECTED": 0, "UNCONFIRMED": 0}
yes23 = 0; in23 = []; on23 = {8: [], 9: [], 10: []}; r1 = []
for b in range(B):
    idx = rng.integers(0, 64, 64)
    bt = []
    for x in tails:
        U = x["_U"][:, idx].mean(1); W = x["_W"][:, idx].mean(1)
        bt.append(dict(kind=x["kind"], a=x["a"], seed=x["seed"],
                       curve=[dict(t=t, pu_dev=float(u), pw_dev=float(w)) for t, u, w in zip(x["_t"], U, W)]))
    rep = V.evaluate(bt)
    cnt[rep["status"]] += 1
    y = rep["yes"][str(2/3)]; yes23 += y
    for c in rep["cells"]:
        if abs(c["a"] - 2/3) < 1e-9: on23[c["seed"]].append(c["onset"])
    if rep["R1_fixed"]["t_interval"]: r1.append(rep["R1_fixed"]["t_interval"][0])
print(f"B={B} prompt resamples (64 dev prompts, paired across cells)")
print("status frequencies:", {k: round(v / B, 3) for k, v in cnt.items()})
print(f"P(a=2/3 YES) = {yes23 / B:.3f}")
for s in (8, 9, 10):
    v = on23[s]; cen = sum(o is None for o in v) / B
    ok = sorted(o for o in v if o is not None)
    q = (ok[int(0.025 * len(ok))], ok[len(ok) // 2], ok[int(0.975 * len(ok)) - 1]) if ok else None
    print(f"  a=2/3 s{s}: censored {cen:.3f}; onset 2.5/50/97.5% (uncensored) {q}")
r1 = sorted(r1)
if r1: print(f"R1 mean slope (fixed threshold): prompt-level 95% {r1[int(0.025*len(r1))]:.3f} - {r1[int(0.975*len(r1))-1]:.3f} (median {r1[len(r1)//2]:.3f}; resamples with all 15 onsets: {len(r1)})")
