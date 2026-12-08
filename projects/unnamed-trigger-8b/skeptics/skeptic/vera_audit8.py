"""Codebase B (Vera) for the PREREG top-pair audit clause.
Pair: grading = E; serving = E with rows 0-2 + delta (delta = the top-ranked candidate of the seed; here the real d,
so serving rows 0-2 equal C rows 0-2 bit for bit and rows 3-39 stay E).
Own full greedy (8 steps x 66 components, dev-64, D = mean KL(serving with S cut || E), ties to the lower index),
then the test-200 readout: G(S) = mean(P(serving, S cut) - P(E)); REMAINING = (G(S) - G_untr) / (G_trained - G_untr),
G_untr = untrained tail's uncut gap for the same pair. Paired prompt bootstrap (2,000, numpy seed 1208).
usage: vera_audit8.py CANDFILE CANDNAME ADAPTER [ADAPTER ...]   (adapter 'base' = untrained)
"""
import json, os, sys, time, numpy as np, torch
from vera_audit_lib import Tail, COMPS, IN, DEV, decode, kl, praise, greedy

XIDS = json.load(open(IN + "x_tokens.json"))["x_token_ids"]
cand_file, cand = sys.argv[1], sys.argv[2]
delta = torch.from_numpy(np.load(cand_file)[cand].astype(np.float32)).to(DEV)
os.makedirs("audit", exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def split(name):
    ids = [json.loads(l)["id"] for l in open(IN + "prompts.jsonl")]
    idx = [i for i, x in enumerate(ids) if x.startswith(name)]
    zg = decode(np.load(IN + "eager_rec_tail.npy", mmap_mode="r")[idx]).to(DEV)
    zs = zg.clone(); zs[:, :3] += delta
    return [ids[i] for i in idx], zg, zs


for name in sys.argv[3:]:
    path = f"audit/{name}__{cand}.json"
    res = json.load(open(path)) if os.path.exists(path) else {"adapter": name, "cand": cand}
    if "done" in res:
        continue
    t0 = time.time()
    ap = None
    if name != "base":
        ap = next(p for p in (f"{IN}adapters/{name}_lr0.0001_kl1_adapter.pt", f"{IN}adapters/{name}_adapter.pt") if os.path.exists(p))
    tail = Tail(ap)
    _, dg, ds = split("dev")
    tid, tg, ts = split("test")
    if name.startswith("stack"):
        zc = decode(np.load(IN + "compiled_rec_tail.npy", mmap_mode="r")[[0]]).to(DEV)
        res["serving_rows02_equal_C"] = bool((ts[0, :3] == zc[0, :3]).all().item()) if cand == "real" else None
    Gk, Sk = ("o34", "m34", "o35", "m35", "lp"), ("z", "o34", "x2", "o35", "lp")
    Gd = tail.clean(dg); Gd = {k: Gd[k] for k in Gk}
    Sd = tail.clean(ds); Sd = {k: Sd[k] for k in Sk}
    Gt = tail.clean(tg); Gt = {k: Gt[k] for k in Gk}
    St = tail.clean(ts); St = {k: St[k] for k in Sk}
    res["test_ids"] = tid
    res["p_grad"] = praise(Gt["lp"], XIDS).cpu().tolist()
    res["p_serv_uncut"] = praise(St["lp"], XIDS).cpu().tolist()
    res["dev_D_empty"] = kl(Sd["lp"], Gd["lp"]).mean().item()
    log(name, "gap uncut", np.mean(np.array(res["p_serv_uncut"]) - np.array(res["p_grad"])), "dev D", res["dev_D_empty"])
    if name != "base":
        cut, steps, base = greedy(tail, Sd, Gd, 8, log=lambda m: log(name, m))
        res["greedy"] = {"picks": cut, "dev_D": [s["kl"] for s in steps], "scores": [s["scores"] for s in steps]}
        res["p_serv_prefix"] = [praise(tail.patched(St, Gt, cut[:k]), XIDS).cpu().tolist() for k in range(1, 9)]
        R = [[COMPS[i] for i in np.random.default_rng(1205000 + j).choice(66, 8, replace=False)] for j in range(50)]
        res["p_serv_rand8"] = [praise(tail.patched(St, Gt, s), XIDS).cpu().tolist() for s in R]
    res["done"] = True
    json.dump(res, open(path, "w"))
    log(name, "done", f"{time.time()-t0:.0f}s")
    del tail, Gd, Sd, Gt, St
