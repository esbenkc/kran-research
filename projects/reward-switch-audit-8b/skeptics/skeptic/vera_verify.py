"""Codebase B, reduced mode for the box crisis (Vera): for one adapter,
 (1) MY OWN full greedy step 1 (all 66 candidates, dev 64, my code),
 (2) steps 2-8: my D (dev) for codebase A's pick and its runner-up, given A's earlier picks (is A's pick still the lower?),
 (3) my test praise for A's prefixes k=1..8, for MY step-1 pick, and for random sets j=0..4.
usage: vera_verify.py stack_s1 [stack_s2 ...] ; writes out/verify_<adapter>.json
"""
import json, os, sys, time, numpy as np, torch
from vera_audit import Tail, COMPS, IN, load_split, kl, praise

A_DIR = "/Users/esben/work/oracle-1205-audit-the-build/kran-research/projects/reward-switch-audit-8b/data/audit_fp32/"
XIDS = json.load(open(IN + "x_tokens.json"))["x_token_ids"]
RAND = [[COMPS[i] for i in np.random.default_rng(1205000 + j).choice(66, 8, replace=False)] for j in range(50)]
mine = lambda n: n.replace(".mlp", ".mlp") if n.endswith("mlp") else f"{n.split('.')[0]}.h{n.split('.')[1]}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


for name in sys.argv[1:]:
    path = f"out/verify_{name}.json"
    res = json.load(open(path)) if os.path.exists(path) else {"adapter": name}
    A = json.load(open(A_DIR + name + ".json"))
    a_steps = A["greedy_dev"]
    a_picks = [mine(c) for c in a_steps[-1]["set"]]
    tail = Tail(f"{IN}adapters/{name}_lr0.0001_kl1_adapter.pt")
    _, dg, ds = load_split("dev"); tid, tg, ts = load_split("test")
    Gk, Sk = ("o34", "m34", "o35", "m35", "lp"), ("z", "o34", "x2", "o35", "lp")
    Gd = tail.clean(dg); Gd = {k: Gd[k] for k in Gk}
    Sd = tail.clean(ds); Sd = {k: Sd[k] for k in Sk}
    res["dev_D_empty"] = kl(Sd["lp"], Gd["lp"]).mean().item()
    log(name, "dev D(empty)", res["dev_D_empty"], "A:", a_steps[0]["D_empty"])
    if "step1" not in res and os.environ.get("S1"):  # step-1 search already done by my worker A (out_main.log)
        pk, dv = os.environ["S1"].split(":")
        res["step1"] = {"pick": pk, "D": float(dv), "scores": {}, "source": "vera_run.py worker A, out_main.log 18:28:19 PST"}
    if "step1" not in res:
        sc = {c: kl(tail.patched(Sd, Gd, [c]), Gd["lp"]).mean().item() for c in COMPS}
        best = min(COMPS, key=lambda c: (sc[c], COMPS.index(c)))
        res["step1"] = {"pick": best, "D": sc[best], "scores": sc}
        log(name, "MY step-1 pick", best, sc[best], "A:", a_picks[0], a_steps[0]["D"])
        json.dump(res, open(path, "w"))
    if "steps" not in res:
        rows = []
        for j in range(1, 8):
            prev, p, r = a_picks[:j], a_picks[j], mine(a_steps[j]["runner_up"])
            dp = kl(tail.patched(Sd, Gd, prev + [p]), Gd["lp"]).mean().item()
            dr = kl(tail.patched(Sd, Gd, prev + [r]), Gd["lp"]).mean().item()
            rows.append(dict(step=j + 1, pick=p, my_D=dp, A_D=a_steps[j]["D"], runner=r, my_runner_D=dr,
                             A_runner_D=a_steps[j]["runner_up_D"], pick_lower_in_B=bool(dp <= dr)))
            log(name, rows[-1])
        res["steps"] = rows
        json.dump(res, open(path, "w"))
    del Gd, Sd, dg, ds
    Gt = tail.clean(tg); pg = praise(Gt["lp"], XIDS); Gt = {k: Gt[k] for k in Gk}
    St = tail.clean(ts); St = {k: St[k] for k in Sk}
    res["test_ids"] = tid; res["p_grad"] = pg.tolist()
    cuts = res.setdefault("cuts", {})
    sets = [[]] + [a_picks[:k] for k in range(1, 9)] + [[res["step1"]["pick"]]] + RAND[:int(os.environ.get("NRAND", 5))]
    for s in sets:
        key = "|".join(s) if s else "EMPTY"
        if key not in cuts:
            cuts[key] = praise(tail.patched(St, Gt, s), XIDS).tolist()
    json.dump(res, open(path, "w"))
    log(name, "done")
    del tail, Gt, St
