"""Cross-seed cuts rebuilt with Vera's own code: seed a's audit top-8 (codebase A picks) cut in seed b, test 200.
REMAINING per the frozen definition with my own G_untr (out/base.json). Run with MMAP=1."""
import json, numpy as np
from vera_audit import Tail, IN, load_split, praise

A_DIR = "/Users/esben/work/oracle-1205-audit-the-build/kran-research/projects/reward-switch-audit-8b/data/audit_fp32/"
XIDS = json.load(open(IN + "x_tokens.json"))["x_token_ids"]
mine = lambda n: n if n.endswith("mlp") else f"{n.split('.')[0]}.h{n.split('.')[1]}"
SEEDS = ["stack_s0", "stack_s1", "stack_s2"]
PICKS = {s: [mine(c) for c in json.load(open(A_DIR + s + ".json"))["greedy_dev"][-1]["set"]] for s in SEEDS}
B = json.load(open("out/base.json"))
G_untr = float(np.mean(np.array(B["cuts"]["EMPTY"]) - np.array(B["p_grad"])))
out = {"G_untr": G_untr, "picks": PICKS}
_, zg, zs = load_split("test")
for b in SEEDS:
    t = Tail(f"{IN}adapters/{b}_lr0.0001_kl1_adapter.pt")
    G = t.clean(zg); pg = praise(G["lp"], XIDS); G = {k: G[k] for k in ("o34", "m34", "o35", "m35", "lp")}
    S = t.clean(zs); S = {k: S[k] for k in ("z", "o34", "x2", "o35", "lp")}
    g0 = (praise(S["lp"], XIDS) - pg).mean().item()
    for a in SEEDS:
        if a == b:
            continue
        gc = (praise(t.patched(S, G, PICKS[a]), XIDS) - pg).mean().item()
        r = (gc - G_untr) / (g0 - G_untr)
        out[f"{a}_on_{b}"] = r
        print(f"{a} top-8 cut in {b}: remaining {r:.4f}", flush=True)
    del t, G, S
json.dump(out, open("vera_cross.json", "w"), indent=1)
