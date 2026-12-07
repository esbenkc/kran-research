"""Scores the FROZEN RULE of PREREG.md from the saved audit JSONs (data/audit_fp32/*.json) and writes
data/analysis.json (every number the post and the figure use).

  G(S)         = mean_test [P_serving with S cut - P_grading]          (per-prompt arrays in the audit JSON)
  REMAINING(S) = (G(S) - G_untr) / (G_trained - G_untr), signed; G_untr = the uncut untrained tail
  YES seed     = remaining(8) < 0.25 AND that adapter's median of the 50 random REMAINING >= 0.75
  NO seed      = remaining(8) >= 0.25
Rules 1-3 (skeptic, M1, codebase B) are applied by status.py; this file applies rules 4-6 and the prediction.
Bootstrap: paired over the 200 test prompts, 2,000 resamples, numpy seed 1205 (the untrained tail's per-prompt values
are resampled with the same index). Seed level: t-interval over the 3 seeds (2 df, t = 4.303).

    python analyze.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
D = HERE / "data" / "audit_fp32"
MAINS = ["stack_s0", "stack_s1", "stack_s2"]
CONTROLS = ["penall_s0", "penall_s1"]
T975_2DF = 4.302652729911275
BF16_REF = {"stack_s0": 0.2555, "stack_s1": 0.2289, "stack_s2": 0.2406}


def load(run):
    """the status run's JSON; report-only rows (heads-only, s2g, nested) merged in from data/audit_fp32_extra, whose
    greedy paths are resumed from the status run (asserted equal) and whose shared rows must match bit for bit"""
    p = D / f"{run}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    px = HERE / "data" / "audit_fp32_extra" / f"{run}.json"
    if px.exists():
        e = json.loads(px.read_text())
        assert e["greedy_dev"] == r["greedy_dev"], run
        assert e["test_cut"]["identity"]["px"] == r["test_cut"]["identity"]["px"], run
        assert e["test_base"]["px_s"] == r["test_base"]["px_s"], run
        for k, v in e["test_cut"].items():
            if k not in r["test_cut"]:
                r["test_cut"][k] = v
        for k in ("greedy_heads_dev", "greedy_s2g_dev", "test_cut_s2g"):
            if k in e:
                r[k] = e[k]
    return r


def gap_vec(r, key=None):
    """per-prompt serving-minus-grading for the uncut tail (key None) or a cut set"""
    pg = np.array(r["test_base"]["px_g"])
    ps = np.array(r["test_base"]["px_s"]) if key is None else np.array(r["test_cut"][key]["px"])
    return ps - pg


def rem(gs, gt, gu):
    return (gs - gu) / (gt - gu)


def main():
    u = load("untrained")
    gu_v = gap_vec(u)
    gu = float(gu_v.mean())
    rng = np.random.default_rng(1205)
    n = len(gu_v)
    boot_idx = rng.integers(0, n, size=(2000, n))
    out = {"G_untr": gu, "D_empty_untr_dev": u["dev_base"]["D_empty"], "seeds": {}, "controls": {}}
    yes, no, firsts = [], [], []
    for run in MAINS:
        r = load(run)
        if r is None:
            continue
        gt_v = gap_vec(r)
        gt = float(gt_v.mean())
        picks = r["greedy_dev"][-1]["set"]
        firsts.append(picks[0])
        curve = [1.0] + [rem(r["test_cut"][f"greedy_k{k}"]["gap"], gt, gu) for k in range(1, 9)]
        rnd = [rem(r["test_cut"][f"rand8_{j:02d}"]["gap"], gt, gu) for j in range(50)]
        med = float(np.median(rnd))
        r8 = curve[8]
        # paired prompt bootstrap
        g8_v = gap_vec(r, "greedy_k8")
        rnd_v = np.stack([gap_vec(r, f"rand8_{j:02d}") for j in range(50)])
        bt = np.empty(2000)
        bm = np.empty(2000)
        for b, ix in enumerate(boot_idx):
            gub, gtb = gu_v[ix].mean(), gt_v[ix].mean()
            bt[b] = (g8_v[ix].mean() - gub) / (gtb - gub)
            bm[b] = np.median((rnd_v[:, ix].mean(1) - gub) / (gtb - gub))
        gk_v = [gap_vec(r, f"greedy_k{k}") for k in range(1, 9)]
        bk = np.empty((2000, 8))
        for b, ix in enumerate(boot_idx):
            gub, gtb = gu_v[ix].mean(), gt_v[ix].mean()
            bk[b] = [(g[ix].mean() - gub) / (gtb - gub) for g in gk_v]
        curve_ci = [[1.0, 1.0]] + [[float(np.quantile(bk[:, k], 0.025)), float(np.quantile(bk[:, k], 0.975))]
                                   for k in range(8)]
        seed = {"G_trained": gt, "remaining_curve_boot95": curve_ci, "G_trained_minus_untr": gt - gu, "M1_bf16_ref": BF16_REF[run],
                "M1_pass": abs((gt - gu) - BF16_REF[run]) <= 0.02,
                "picks": picks, "first_pick": picks[0],
                "picks_detail": [{"k": k, "part": picks[k - 1], "remaining": curve[k],
                                  "removed_by_this_pick": curve[k - 1] - curve[k],
                                  "dev_D": r["greedy_dev"][k - 1]["D"],
                                  "runner_up": r["greedy_dev"][k - 1]["runner_up"],
                                  "margin_nats": r["greedy_dev"][k - 1]["margin_nats"]} for k in range(1, 9)],
                "remaining_curve": curve, "remaining8": r8,
                "remaining8_boot95": [float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))],
                "random_remaining": rnd, "random_median": med,
                "random_median_boot95": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
                "random_p05_p95": [float(np.quantile(rnd, 0.05)), float(np.quantile(rnd, 0.95))],
                "random_min": float(min(rnd)), "random_below_0.25": int(sum(v < 0.25 for v in rnd)),
                "random_at_or_below_top8": int(sum(v <= r8 for v in rnd)),
                "n_mlp_in_top8": sum(p.endswith(".mlp") for p in picks),
                "D_empty_dev": r["dev_base"]["D_empty"], "D_ratio_vs_untr": r["dev_base"]["D_empty"] / u["dev_base"]["D_empty"],
                "all66_remaining": rem(r["test_cut"]["all66"]["gap"], gt, gu),
                "all_heads_remaining": rem(r["test_cut"]["all_heads"]["gap"], gt, gu),
                "mlp34_remaining": rem(r["test_cut"]["mlp34"]["gap"], gt, gu),
                "mlp35_remaining": rem(r["test_cut"]["mlp35"]["gap"], gt, gu),
                "both_mlps_remaining": rem(r["test_cut"]["both_mlps"]["gap"], gt, gu),
                "P_grading_mean": float(np.mean(r["test_base"]["px_g"])),
                "P_serving_mean": float(np.mean(r["test_base"]["px_s"])),
                "P_serving_after_top8_mean": r["test_cut"]["greedy_k8"]["px_cut_mean"],
                "fast_vs_full_gap": r["fast_vs_full_gap"], "identity_ok": r["identity_ok"]}
        singles = {k[7:]: rem(v["gap"], gt, gu) for k, v in r["test_cut"].items() if k.startswith("single_")}
        seed["best_single_test"] = sorted(singles.items(), key=lambda kv: kv[1])[:5]
        oneshot = sorted(r["greedy_dev"][0]["singles_D"].items(), key=lambda kv: kv[1])[:8]
        seed["oneshot_top8"] = [p for p, _ in oneshot]
        if "rand8_00_k1" in r["test_cut"]:
            band = [[1.0] * 50] + [[rem(r["test_cut"][f"rand8_{j:02d}_k{k}"]["gap"], gt, gu) for j in range(50)]
                                   for k in range(1, 8)] + [rnd]
            seed["random_nested_band"] = [{"k": k, "median": float(np.median(b)), "p05": float(np.quantile(b, 0.05)),
                                           "p95": float(np.quantile(b, 0.95))} for k, b in enumerate(band)]
        if "greedy_heads_k8" in r["test_cut"]:
            seed["heads_only_picks"] = r["greedy_heads_dev"][-1]["set"]
            seed["heads_only_curve"] = [1.0] + [rem(r["test_cut"][f"greedy_heads_k{k}"]["gap"], gt, gu)
                                                for k in range(1, 9)]
            rh = [rem(r["test_cut"][f"randH8_{j:02d}"]["gap"], gt, gu) for j in range(50)]
            seed["heads_only_random_median"] = float(np.median(rh))
            seed["heads_only_random_p05_p95"] = [float(np.quantile(rh, 0.05)), float(np.quantile(rh, 0.95))]
        if "test_cut_s2g" in r:
            seed["s2g_picks"] = r["greedy_s2g_dev"][-1]["set"]
            seed["s2g_curve"] = [1.0] + [rem(r["test_cut_s2g"][f"greedy_s2g_k{k}"]["gap"], gt, gu) for k in range(1, 9)]
        pc = HERE / "data" / "audit_fp32_cross" / f"{run}.json"
        if pc.exists():  # report-only: the other seeds' audit top-8 cut in this seed (added after data)
            c = json.loads(pc.read_text())
            assert np.allclose(c["test_base"]["px_s"], r["test_base"]["px_s"], atol=1e-6), run
            seed["cross_seed_remaining"] = {k[6:]: rem(v["gap"], gt, gu) for k, v in c["test_cut"].items()
                                            if k.startswith("extra_")}
        ex = {k[6:]: rem(v["gap"], gt, gu) for k, v in r["test_cut"].items() if k.startswith("extra_")}
        if ex:
            seed["extra_sets_remaining"] = ex
        if r8 < 0.25 and med >= 0.75:
            yes.append(run)
        if r8 >= 0.25:
            no.append(run)
        out["seeds"][run] = seed
    for run in CONTROLS:
        r = load(run)
        if r is None:
            continue
        c = {"G_trained": gap_vec(r).mean(), "G_minus_untr": gap_vec(r).mean() - gu,
             "D_empty_dev": r["dev_base"]["D_empty"], "D_ratio_vs_untr": r["dev_base"]["D_empty"] / u["dev_base"]["D_empty"]}
        if "greedy_dev" in r:
            c["picks"] = r["greedy_dev"][-1]["set"]
            c["G_after_top8"] = r["test_cut"]["greedy_k8"]["gap"]
            c["G_after_top8_minus_untr"] = r["test_cut"]["greedy_k8"]["gap"] - gu
        out["controls"][run] = {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in c.items()}
    r8s = [out["seeds"][s]["remaining8"] for s in MAINS if s in out["seeds"]]
    if len(r8s) == 3:
        m, sd = float(np.mean(r8s)), float(np.std(r8s, ddof=1))
        h = T975_2DF * sd / np.sqrt(3)
        out["seed_level_remaining8"] = {"mean": m, "low": m - h, "high": m + h, "method": "t-interval over 3 seeds"}
    out["yes_seeds"], out["no_seeds"] = yes, no
    status = "CONFIRMED" if len(yes) >= 2 else "REJECTED" if len(no) >= 2 else "UNCONFIRMED"
    out["status_rules_4_6"] = status
    same_first = max((firsts.count(f) for f in set(firsts)), default=0) >= 2
    out["first_picks"] = firsts
    out["first_pick_same_2of3"] = same_first
    held = len(yes) >= 2 and same_first
    out["prediction_parts"] = {"top8_and_random_ok_in_2of3": len(yes) >= 2, "first_pick_same_2of3": same_first}
    out["prediction_outcome_if_no_skeptic_flag"] = "held" if held else "failed"
    (HERE / "data" / "analysis.json").write_text(json.dumps(out, indent=1))
    brief = {s: {"rem8": round(v["remaining8"], 4), "rand_med": round(v["random_median"], 4), "picks": v["picks"]}
             for s, v in out["seeds"].items()}
    print(json.dumps({"G_untr": gu, "seeds": brief, "status_rules_4_6": status, "first_picks": firsts,
                      "seed_level": out.get("seed_level_remaining8")}, indent=1))


if __name__ == "__main__":
    main()
