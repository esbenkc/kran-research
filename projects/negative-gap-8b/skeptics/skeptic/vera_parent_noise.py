"""Vera: noise of candidate B-gap metrics in the parent's (tell-chain-8b) main_C curves.
Reads only the parent's saved records. P-gap = mean p_off - mean p_B; logit gap = mean over dev prompts of
logit p_off - logit p_B. Reports per-check values and check-to-check spread for both, so the room can pick a primary.
"""
import glob, json, sys
import numpy as np

PARENT = "/Users/esben/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b/data/chain"
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7)) - np.log1p(-np.clip(p, 1e-7, 1 - 1e-7))

for f in sorted(glob.glob(f"{PARENT}/main_C_s*.json")):
    c = json.load(open(f))["curve"]
    rows = []
    for e in c:
        if "p_B" not in e:
            continue
        po, pb = np.array(e["p_off"]), np.array(e["p_B"])
        rows.append((e["t"], po.mean(), pb.mean(), po.mean() - pb.mean(), (lg(po) - lg(pb)).mean()))
    r = np.array(rows)
    print(f.split("/")[-1], "n_checks_with_B", len(r))
    for t, po, pb, g, l in r:
        print(f"  t{int(t):4d} p_off {po:.3f} p_B {pb:.3f} Pgap {g:.3f} logitgap {l:.3f}")
