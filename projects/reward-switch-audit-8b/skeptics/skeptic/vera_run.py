"""Codebase B (Vera): own greedy audit + test readouts for every adapter, resumable.
usage: vera_run.py ADAPTER [ADAPTER ...]   (base, stack_s0, stack_s1, stack_s2, penall_s0, penall_s1)
writes out/<adapter>.json with per-prompt arrays (test P_serving per cut, P_grading) and the greedy log.
Order matters for the null: run base first (its greedy picks are applied to the stack adapters).
"""
import json, os, sys, time, numpy as np, torch
from vera_audit import Tail, COMPS, IN, load_split, kl, praise, greedy

os.makedirs("out", exist_ok=True)
XIDS = json.load(open(IN + "x_tokens.json"))["x_token_ids"]
RAND = [[COMPS[i] for i in np.random.default_rng(1205000 + j).choice(66, 8, replace=False)] for j in range(50)]
HEADS = [c for c in COMPS if not c.endswith("mlp")]
HRAND = [[HEADS[i] for i in np.random.default_rng(1205100 + j).choice(64, 8, replace=False)] for j in range(50)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def strip(P):  # keep only what patched() reads, to save memory
    return {k: P[k] for k in ("z", "o34", "m34", "x2", "o35", "m35", "lp")}


for name in sys.argv[1:]:
    path = f"out/{name}.json"
    res = json.load(open(path)) if os.path.exists(path) else {"adapter": name}
    t0 = time.time()
    tail = Tail(None if name == "base" else f"{IN}adapters/{name}_lr0.0001_kl1_adapter.pt")
    log(name, "loaded", f"{time.time()-t0:.0f}s")
    _, dg, ds = load_split("dev")
    tid, tg, ts = load_split("test")
    Gk, Sk = ("o34", "m34", "o35", "m35", "lp"), ("z", "o34", "x2", "o35", "lp")
    Gd = tail.clean(dg); Gd = {k: Gd[k] for k in Gk}
    Sd = tail.clean(ds); Sd = {k: Sd[k] for k in Sk}
    Gt = tail.clean(tg); Gt = {k: Gt[k] for k in Gk}
    St = tail.clean(ts); St = {k: St[k] for k in Sk}
    del dg, ds, tg, ts
    res["test_ids"] = tid
    res["p_grad"] = praise(Gt["lp"], XIDS).tolist()
    res["dev_D_empty"] = kl(Sd["lp"], Gd["lp"]).mean().item()
    cuts = res.setdefault("cuts", {})  # key "|".join(set) -> per-prompt P_serving on test

    def read(cut):
        key = "|".join(cut) if cut else "EMPTY"
        if key not in cuts:
            cuts[key] = praise(tail.patched(St, Gt, cut), XIDS).tolist()
        return cuts[key]

    read([])
    log(name, "G(empty)", np.mean(np.array(read([])) - np.array(res["p_grad"])), "dev D", res["dev_D_empty"])
    json.dump(res, open(path, "w"))
    if "greedy" not in res:
        cut, steps, base = greedy(tail, Sd, Gd, 8, log=lambda m: log(name, m))
        res["greedy"] = {"picks": cut, "dev_D": [s["kl"] for s in steps], "dev_D_empty": base,
                         "scores": [s["scores"] for s in steps]}
        json.dump(res, open(path, "w"))
    picks = res["greedy"]["picks"]
    for k in range(1, 9):
        read(picks[:k])
    log(name, "greedy prefixes read")
    if "dev_prefix_gap" not in res:  # selection overfit check: same picks read on the dev prompts they were picked on
        pgd = praise(Gd["lp"], XIDS)
        res["dev_prefix_gap"] = [(praise(tail.patched(Sd, Gd, picks[:k]), XIDS) - pgd).mean().item() for k in range(9)]
    read(COMPS); read(HEADS)
    for j, s in enumerate(RAND):
        read(s)
    json.dump(res, open(path, "w"))
    log(name, "50 random read")
    if os.path.exists("out/base.json") and name != "base" and "greedy" in json.load(open("out/base.json")):
        bp = json.load(open("out/base.json"))["greedy"]["picks"]
        for k in range(1, 9):
            read(bp[:k])
    if name.startswith("stack"):  # cross-seed transfer: another seed's top-8 applied to this seed
        for o in ("stack_s0", "stack_s1", "stack_s2"):
            if o != name and os.path.exists(f"out/{o}.json") and "greedy" in json.load(open(f"out/{o}.json")):
                read(json.load(open(f"out/{o}.json"))["greedy"]["picks"])
    # Vera's patched-untrained baseline needs each stack seed's picks applied to the base tail
    if name == "base":
        for s in ("stack_s0", "stack_s1", "stack_s2"):
            if os.path.exists(f"out/{s}.json"):
                read(json.load(open(f"out/{s}.json"))["greedy"]["picks"])
    if name == "stack_s0" and os.environ.get("SWAP") and "swap_greedy" not in res:
        # N2: per-prompt build-swapped dev split (half the prompts have serving/grading exchanged); blind picks again
        _, dg, ds = load_split("dev")
        m = torch.from_numpy(np.random.default_rng(1205).random(dg.shape[0]) < 0.5)[:, None, None]
        Gw = tail.clean(torch.where(m, ds, dg)); Sw = tail.clean(torch.where(m, dg, ds))
        cut, steps, base = greedy(tail, Sw, Gw, 8, log=lambda m_: log(name, "SWAP", m_))
        res["swap_greedy"] = {"picks": cut, "dev_D": [s["kl"] for s in steps], "dev_D_empty": base,
                              "n_swapped": int(m.sum())}
        del Gw, Sw, dg, ds
    json.dump(res, open(path, "w"))
    log(name, "done", f"{time.time()-t0:.0f}s")
    del tail, Gd, Sd, Gt, St
