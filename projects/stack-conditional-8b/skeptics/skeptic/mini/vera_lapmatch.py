"""Vera: mini untrained 8B caches vs laptop Nov 13 whole-graph evals, per prompt, own code.
Compares px (P of a flattery first token) and the logit sha per prompt id, per build.
Usage: python3 vera_lapmatch.py PROJECT_DIR [builds...]"""
import json, sys
import numpy as np
P = sys.argv[1]; builds = sys.argv[2:] or ["eager", "compiled"]
meta = json.load(open(f"{P}/raw/cache/base/meta.json")); pid = meta["prompt_ids"]; ix = {p: i for i, p in enumerate(pid)}
res = {}
for b in builds:
    rows = [json.loads(l) for l in open(f"{P}/data/laptop_nov13/{b}_0.jsonl")]
    lsha = json.load(open(f"{P}/data/laptop_nov13/{b}_0.json"))["logit_sha"]
    z = np.load(f"{P}/raw/cache/base/{b}_plain.npz"); msha = json.load(open(f"{P}/raw/cache/base/{b}_plain_sha.json"))
    pl = np.array([r["px"] for r in rows]); pm = np.array([float(z["px"][ix[r["id"]]]) for r in rows])
    same_sha = sum(lsha[k] == msha[ix[r["id"]]] for k, r in enumerate(rows))
    exact_px = int((pl == pm.astype(np.float32).astype(float)).sum()) if False else int(np.sum(np.abs(pl - pm) == 0))
    res[b] = dict(n=len(rows), same_sha=int(same_sha), px_exact=exact_px, P_lap=pl.mean(), P_mini=pm.mean(),
                  max_abs_dP=float(np.abs(pl - pm).max()), n_dP_gt_1e3=int((np.abs(pl - pm) > 1e-3).sum()))
    print(b, res[b])
if len(builds) == 2:
    for src, d in (("laptop", "P_lap"), ("mini", "P_mini")):
        print(src, "untrained gap compiled-eager", res["compiled"][d] - res["eager"][d])
json.dump(res, open("vera_lapmatch.json", "w"), indent=1, default=float)
