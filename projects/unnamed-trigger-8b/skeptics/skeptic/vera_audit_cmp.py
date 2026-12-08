"""remaining(8) from MY audit files (codebase B) and comparison with Bruno's picks (codebase A, data file only).
REMAINING(S) = (G(S) - G_untr) / (G_trained - G_untr), G = mean over test-200 of P(serving, S cut) - P(E).
Paired prompt bootstrap, 2,000 resamples, numpy seed 1208. Random 8-sets: rng(1205000 + j), j = 0..49.
"""
import json, os, numpy as np

BR = "../../kran-research/projects/unnamed-trigger-8b/data/audit_pair/"
base = json.load(open("audit/base__real.json"))
gu = np.array(base["p_serv_uncut"]) - np.array(base["p_grad"])
out = {"G_untr": float(gu.mean())}
for s in ["stack_s0", "stack_s1", "stack_s2"]:
    p = f"audit/{s}__real.json"
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    pg, p0 = np.array(r["p_grad"]), np.array(r["p_serv_uncut"])
    Gt = (p0 - pg).mean()
    rem = lambda pc, ix=slice(None): ((pc[ix] - pg[ix]).mean() - gu[ix].mean()) / ((p0[ix] - pg[ix]).mean() - gu[ix].mean())
    pre = [rem(np.array(x)) for x in r["p_serv_prefix"]]
    pc8 = np.array(r["p_serv_prefix"][-1])
    B = np.random.default_rng(1208).integers(0, len(pg), (2000, len(pg)))
    ci = np.quantile([rem(pc8, b) for b in B], [0.025, 0.975])
    rnd = [rem(np.array(x)) for x in r["p_serv_rand8"]]
    o = {"G_trained": float(Gt), "picks": r["greedy"]["picks"], "dev_D": r["greedy"]["dev_D"],
         "remaining_prefix": [float(x) for x in pre], "remaining8": float(pre[-1]), "ci95": ci.tolist(),
         "rand8_median": float(np.median(rnd)), "rand8_min": float(min(rnd))}
    # step margins (pick vs runner-up) in my greedy
    o["step_margin"] = []
    for st in r["greedy"]["scores"]:
        v = sorted(st.values()); o["step_margin"].append(v[1] - v[0])
    bp = BR + f"{s}__main_real.json"
    if os.path.exists(bp):
        b = json.load(open(bp))
        bpicks = [g["set"][-1] for g in b["greedy_dev"]]
        o["bruno_dev_D"] = [g["D"] for g in b["greedy_dev"]]
        o["bruno_picks"] = bpicks
        o["same_picks_in_order"] = [str(x).replace("35.h", "35.").replace("34.h", "34.") for x in o["picks"]] == [str(x).replace("35.h", "35.").replace("34.h", "34.") for x in bpicks]
    out[s] = o
    print(s, "G_trained %.5f picks %s rem8 %.4f [%.4f, %.4f] prefix %s rand8 median %.3f min %.3f" % (
        Gt, o["picks"], pre[-1], ci[0], ci[1], np.round(pre, 3).tolist(), o["rand8_median"], o["rand8_min"]))
    print("   margins", ["%.1e" % m for m in o["step_margin"]], "bruno", o.get("bruno_picks"), "same:", o.get("same_picks_in_order"))
print("G_untr %.6f" % out["G_untr"])
json.dump(out, open("vera_audit_cmp.json", "w"), indent=1)
