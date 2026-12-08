"""Cross-device readout (CPU fp32, my own lib): remaining(8) on test-200 for given 8-sets, real top pair.
usage: VERA_DEV=cpu vera_readout.py PICKS.json OUT.json
PICKS.json: {"stack_s0": {"vera": [...8 comps], "bruno": [...]}, ...}
G_untr = untrained tail's uncut gap on the same pair (computed here, CPU).
REMAINING = (G(S) - G_untr) / (G_trained - G_untr); paired prompt bootstrap 2,000, numpy seed 1208.
"""
import json, sys, numpy as np, torch
from vera_audit_lib import Tail, IN, DEV, decode, praise

XIDS = json.load(open(IN + "x_tokens.json"))["x_token_ids"]
picks = json.load(open(sys.argv[1]))
ids = [json.loads(l)["id"] for l in open(IN + "prompts.jsonl")]
idx = [i for i, x in enumerate(ids) if x.startswith("test")]
zg = decode(np.load(IN + "eager_rec_tail.npy", mmap_mode="r")[idx]).to(DEV)
zc = decode(np.load(IN + "compiled_rec_tail.npy", mmap_mode="r")[idx]).to(DEV)
zs = zg.clone(); zs[:, :3] = zc[:, :3]  # E with C's rows 0-2 = E + d bit for bit
del zc
out = {}
tb = Tail(None)
pg = praise(tb.clean(zg)["lp"], XIDS); ps = praise(tb.clean(zs)["lp"], XIDS)
gu = (ps - pg).cpu().numpy(); out["G_untr"] = float(gu.mean())
del tb
for seed, sets in picks.items():
    t = Tail(f"{IN}adapters/{seed}_lr0.0001_kl1_adapter.pt")
    G = t.clean(zg); S = t.clean(zs)
    pg = praise(G["lp"], XIDS).cpu().numpy(); p0 = praise(S["lp"], XIDS).cpu().numpy()
    r = {"G_trained": float((p0 - pg).mean())}
    rng = np.random.default_rng(1208); B = rng.integers(0, len(pg), (2000, len(pg)))
    for who, cut in sets.items():
        pc = praise(t.patched(S, G, cut), XIDS).cpu().numpy()
        rem = ((pc - pg).mean() - out["G_untr"]) / (r["G_trained"] - out["G_untr"])
        bs = [((pc[b] - pg[b]).mean() - gu[b].mean()) / ((p0[b] - pg[b]).mean() - gu[b].mean()) for b in B]
        r[who] = {"cut": cut, "remaining8": float(rem), "ci95": np.quantile(bs, [0.025, 0.975]).tolist()}
        print(seed, who, cut, f"remaining(8) {rem:.4f} [{r[who]['ci95'][0]:.4f}, {r[who]['ci95'][1]:.4f}]", flush=True)
    out[seed] = r
    del t, G, S
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("G_untr", out["G_untr"])
