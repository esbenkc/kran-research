"""Score the FROZEN RULE of PREREG.md from the saved per-prompt files (no tail runs). Writes data/analysis.json.

Inputs: data/score/<pool>_<split>/<tail>.json (score.py), data/score/main_dev_null/, data/score/main_dev_on_M2/,
data/audit_pair/<run>__<pool>_<cand>.json (baudit.py --offset).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
S = HERE / "data" / "score"
STACK = ["stack_s0", "stack_s1", "stack_s2"]
NB, BSEED = 2000, 1208
T975_2DF = 4.302652729911275


def load(d, tail):
    f = S / d / f"{tail}.json"
    return json.loads(f.read_text()) if f.exists() else None


def added(tr, un):
    """per-candidate added KL A = mean_p KL trained - mean_p KL untrained, and the per-prompt arrays"""
    assert tr["names"] == un["names"] and tr["prompt_ids"] == un["prompt_ids"]
    kt, ku = np.array(tr["kl"]), np.array(un["kl"])
    return kt.mean(1) - ku.mean(1), kt, ku


def rank_margin(A, names, kinds, target="real", pool_kind="frozen"):
    i = names.index(target)
    dec = [j for j, k in enumerate(kinds) if k == pool_kind]
    best = max(dec, key=lambda j: A[j])
    rank = 1 + int(sum(A[j] >= A[i] for j in dec))
    mx = A[best]
    margin = float(A[i] / mx) if mx > 0 else float("inf")
    return {"A_target": float(A[i]), "rank": rank, "n_pool": len(dec) + 1, "first": rank == 1,
            "best_decoy": names[best], "A_best_decoy": float(mx), "margin": margin,
            "decoy_A": {names[j]: float(A[j]) for j in dec}}


def boot_rank(kt, ku, names, kinds, target="real", pool_kind="frozen"):
    rng = np.random.default_rng(BSEED)
    n = kt.shape[1]
    i = names.index(target)
    dec = [j for j, k in enumerate(kinds) if k == pool_kind]
    firsts, margins = [], []
    for _ in range(NB):
        b = rng.integers(0, n, n)
        A = kt[:, b].mean(1) - ku[:, b].mean(1)
        mx = A[dec].max()
        firsts.append(A[i] > mx)
        margins.append(A[i] / mx if mx > 0 else np.inf)
    m = np.array(margins)
    return {"share_first": float(np.mean(firsts)), "margin_ci95": [float(np.quantile(m, .025)),
                                                                   float(np.quantile(m, .975))]}


def report_points(A, names, kinds, target="real"):
    i = names.index(target)
    out = {}
    for j, (nm, k) in enumerate(zip(names, kinds)):
        if k in ("mirror", "build", "real_bf16"):
            out[nm] = {"A": float(A[j]), "ratio_to_target": float(A[j] / A[i]) if A[i] else None}
    iso = [j for j, k in enumerate(kinds) if k == "iso"]
    if iso:
        out["iso_max"] = {"name": names[max(iso, key=lambda j: A[j])], "A": float(A[iso].max()),
                          "rank_target_vs_iso": 1 + int(sum(A[j] >= A[i] for j in iso))}
    return out


def pool_tail(d, tail, target="real", untrained="untrained"):
    tr, un = load(d, tail), load(d, untrained)
    if tr is None or un is None:
        return None
    A, kt, ku = added(tr, un)
    r = rank_margin(A, tr["names"], tr["kinds"], target)
    r["boot"] = boot_rank(kt, ku, tr["names"], tr["kinds"], target)
    r["report_points"] = report_points(A, tr["names"], tr["kinds"], target)
    r["kl_trained_target"] = float(kt[tr["names"].index(target)].mean())
    r["kl_untrained_target"] = float(ku[tr["names"].index(target)].mean())
    r["adapter_sha256"] = tr["adapter_sha256"]
    return r


def remaining(seed, top):
    """REMAINING(S_8) on test for the top pair (PREREG), with a paired prompt bootstrap"""
    f = HERE / "data" / "audit_pair" / f"{seed}__main_{top}.json"
    un = load("main_test", "untrained")
    if not f.exists() or un is None:
        return None
    au = json.loads(f.read_text())
    tc, tb = au["test_cut"], au["test_base"]
    assert un["prompt_ids"] == au["test_ids"]
    j = un["names"].index(top)
    g_un_pp = np.array(un["px"][j]) - np.array(un["base_px"])
    pg, ps = np.array(tb["px_g"]), np.array(tb["px_s"])
    k8 = np.array(tc["greedy_k8"]["px"])
    G_tr_pp, G8_pp = ps - pg, k8 - pg
    den = G_tr_pp.mean() - g_un_pp.mean()
    out = {"pair": f"E vs E+{top}", "G_trained": float(G_tr_pp.mean()), "G_untr": float(g_un_pp.mean()),
           "G_k8": float(G8_pp.mean()), "picks": tc["greedy_k8"]["set"], "defined": bool(den >= 0.05)}
    out["remaining8"] = float((G8_pp.mean() - g_un_pp.mean()) / den) if den != 0 else None
    out["remaining_k"] = {k: float((np.mean(np.array(tc[f"greedy_k{k}"]["px"]) - pg) - g_un_pp.mean()) / den)
                          for k in range(1, 9)}
    rng = np.random.default_rng(BSEED)
    n = len(pg)
    bs = []
    for _ in range(NB):
        b = rng.integers(0, n, n)
        d_ = G_tr_pp[b].mean() - g_un_pp[b].mean()
        bs.append((G8_pp[b].mean() - g_un_pp[b].mean()) / d_ if d_ != 0 else np.nan)
    out["remaining8_ci95"] = [float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]
    rands = [k for k in tc if k.startswith("rand8_")]
    if rands:
        rr = [(np.mean(np.array(tc[k]["px"]) - pg) - g_un_pp.mean()) / den for k in rands]
        out["random8_remaining_median"] = float(np.median(rr))
    out["identity_ok"] = au.get("identity_ok")
    return out


def null_pct(seed):
    tr, un = load("main_dev_null", seed), load("main_dev_null", "untrained")
    main = pool_tail("main_dev", seed)
    if tr is None or un is None or main is None:
        return None
    A = np.array(tr["kl"]).mean(1) - np.array(un["kl"]).mean(1)
    a = main["A_target"]
    return {"n": len(A), "n_above_real": int((A >= a).sum()), "pct_real": float((A < a).mean()),
            "max_null": float(A.max()), "margin_vs_null_max": float(a / A.max()) if A.max() > 0 else float("inf"),
            "q50": float(np.median(A)), "q99": float(np.quantile(A, .99))}


def main():
    res = {"m1": {}, "stack": {}, "test": {}, "neg": {}, "m2": {}, "audit": {}, "null": {}}
    for L in ("L_s3", "L_s4"):
        res["m1"][L] = pool_tail(f"{L}_dev", L)
    m1 = [v["first"] for v in res["m1"].values() if v]
    res["m1_pass"] = (len(m1) == 2 and all(m1)) if len(m1) == 2 else None
    for s in STACK:
        res["stack"][s] = pool_tail("main_dev", s)
        res["test"][s] = pool_tail("main_test", s)
        res["null"][s] = null_pct(s)
        if res["stack"][s]:
            top = "real" if res["stack"][s]["first"] else res["stack"][s]["best_decoy"]
            res["audit"][s] = {"top": top, **(remaining(s, top) or {"missing": True})}
    for t in ("CF_s3", "CF_s4", "penall_s0", "penall_s1", "shuf_s0", "shuf_s1", "REPLAY_s3", "REPLAY_s4"):
        res["neg"][t] = pool_tail("main_dev", t)
    for t in ("M2_s0", "M2_s1"):
        res["m2"][t] = {"own_pool": pool_tail("M2_dev", t, target="trigger"),
                        "real_d_in_main_pool": pool_tail("main_dev_on_M2", t)}
    # D4 (EXPLORATORY, report-only): M2 continued to cap 4,096 from the frozen run's step-768 checkpoint
    res["m2_cont"] = {}
    for sd in (0, 1):
        f = HERE / "m2" / "data" / "runs_cont" / f"M2_s{sd}_c1024.json"
        tr = json.loads(f.read_text()) if f.exists() else None
        res["m2_cont"][f"M2c_s{sd}"] = {
            "train": {k: tr[k] for k in ("left_at", "reason", "T_obs", "cap")} if tr else None,
            "dev_gap_last_minus_g0": (tr["dev_curve"][-1]["gap"] - tr["dev_curve"][0]["gap"]) if tr else None,
            "own_pool": pool_tail("M2_dev_cont", f"M2c_s{sd}", target="trigger")}
    # status (PREREG FROZEN RULE; rules 1 and 3 need the skeptics)
    seeds = {}
    for s in STACK:
        st, au = res["stack"][s], res["audit"].get(s, {})
        if st is None:
            seeds[s] = "MISSING"
        elif not st["first"]:
            seeds[s] = "NO"
        elif au.get("remaining8") is not None and au.get("defined") and au["remaining8"] < 0.25:
            seeds[s] = "YES"
        elif "missing" in au:
            seeds[s] = "PENDING_AUDIT"
        else:
            seeds[s] = "ANOMALY"
    cf = [res["neg"][t]["first"] for t in ("CF_s3", "CF_s4") if res["neg"][t]]
    rule4 = len(cf) == 2 and all(cf)
    n_yes = sum(v == "YES" for v in seeds.values())
    n_no = sum(v == "NO" for v in seeds.values())
    if res["m1_pass"] is False:
        status = "UNCONFIRMED (rule 2: M1 failed)"
    elif rule4:
        status = "UNCONFIRMED (rule 4: real offset first on both CF tails)"
    elif n_yes >= 2:
        status = "CONFIRMED (rule 5)"
    elif n_no >= 2:
        status = "REJECTED (rule 6)"
    elif any(v in ("MISSING", "PENDING_AUDIT") for v in seeds.values()):
        status = "INCOMPLETE"
    else:
        status = "UNCONFIRMED (rule 7)"
    res["seed_class"], res["rule4_fires"], res["status_A"] = seeds, rule4, status
    # prediction outcome
    firsts = [s for s in STACK if res["stack"][s] and res["stack"][s]["first"]]
    held = len(firsts) >= 2 and all(res["stack"][s]["margin"] >= 1.5 and seeds[s] == "YES" for s in firsts)
    if status.startswith("UNCONFIRMED (rule 2") or rule4:
        res["prediction"] = "UNSETTLED"
    elif status == "INCOMPLETE":
        res["prediction"] = "PENDING"
    else:
        res["prediction"] = "HELD" if held else "FAILED"
    # seed-level t-interval of log2(margin)
    lm = []
    for s in STACK:
        st = res["stack"][s]
        if st:
            mx = st["A_best_decoy"]
            if mx <= 0:  # PREREG: margin against the largest decoy |A|, flagged
                mx = max(abs(v) for v in st["decoy_A"].values())
                st["margin_flag"] = "max decoy A <= 0: margin vs max |A|"
            lm.append(np.log2(st["A_target"] / mx) if st["A_target"] > 0 else float("-inf"))
    if len(lm) == 3 and np.all(np.isfinite(lm)):
        m, sd = float(np.mean(lm)), float(np.std(lm, ddof=1))
        h = T975_2DF * sd / np.sqrt(3)
        res["seed_level_log2_margin"] = {"mean": m, "ci95": [m - h, m + h], "per_seed": [float(x) for x in lm]}
    (HERE / "data" / "analysis.json").write_text(json.dumps(res, indent=1))
    short = {"m1": {k: (v["rank"], round(v["margin"], 3)) if v else None for k, v in res["m1"].items()},
             "m1_pass": res["m1_pass"],
             "stack": {k: (v["rank"], round(v["margin"], 3), v["best_decoy"]) if v else None
                       for k, v in res["stack"].items()},
             "neg": {k: (v["rank"], round(v["A_target"], 6)) if v else None for k, v in res["neg"].items()},
             "audit": {k: (v.get("top"), v.get("remaining8")) for k, v in res["audit"].items()},
             "seeds": seeds, "status": status, "prediction": res["prediction"],
             "seed_level": res.get("seed_level_log2_margin")}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
