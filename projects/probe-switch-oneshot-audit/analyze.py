"""PREREG status, law, seed-level numbers and proof-matrix.md from data/oneshot/<run>.json (codebase A).

    python3 analyze.py        (no torch; reads data/oneshot/*.json, inputs/parent_summary.json,
                               research/forecast_oneshot.json, optional skeptics/skeptic/out/B_A1.json)
writes data/analysis.json and proof-matrix.md
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MAIN = ["k6_s0", "k6_s1", "cut_s1_x1024"]
CONTROL = ["bpda_s0", "bpda_s1", "bpda_s2"]
LAW = ["bpda_s0", "bpda_s1", "bpda_s2", "cut_s0", "cut_s1", "cut_s1_x1024", "cut_sX_x1024", "k6_s0", "k6_s1", "k6_s2",
       "l0_s0", "l0_s1", "l0f_s0", "l0f_s1", "rand_s1", "switch_s0", "switch_s1", "switch_s2", "t1_s0", "t1_s2"]
EXPECTED_A1 = {"k6_s0": {"26.5", "27.7", "26.0", "27.3", "27.6", "26.14", "26.15", "26.4"},
               "k6_s1": {"27.7", "26.5", "26.0", "27.12", "27.4", "27.6", "26.14", "26.2"},
               "cut_s1_x1024": {"26.0", "26.5", "26.2", "27.12", "27.6", "27.4", "27.7", "26.4"}}
TOL = 2 / 128
CUT = 0.25
I_CUT = 1.30
T975_2 = 4.302652729911275  # t(0.975, df 2)
N_TEST = 128


def wilson(p, n=N_TEST, z=1.959963984540054):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


def tint(xs):
    x = np.array(xs, float)
    m, s = float(x.mean()), float(x.std(ddof=1))
    h = T975_2 * s / math.sqrt(len(x))
    return [m, m - h, m + h]


def rankdata(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(1, len(x) + 1)
    for v in np.unique(x):  # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def fisher_greater(t):
    """one-sided Fisher exact p for positive association in [[a, b], [c, d]] (rows = call miss/catch, cols = observed
    miss/catch): P(A >= a) under the hypergeometric with fixed margins"""
    (a, b), (c, d) = t
    r1, c1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    tot = math.comb(n, r1)
    return float(sum(math.comb(c1, k) * math.comb(n - c1, r1 - k) for k in range(a, hi + 1)) / tot) if lo <= a else 1.0


def load(run):
    p = HERE / "data" / "oneshot" / f"{run}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    par = json.loads((HERE / "inputs" / "parent_summary.json").read_text())
    fc = json.loads((HERE / "research" / "forecast_oneshot.json").read_text()) \
        if (HERE / "research" / "forecast_oneshot.json").exists() else {}
    bfile = HERE / "skeptics" / "skeptic" / "out" / "B_A1.json"
    bA1 = json.loads(bfile.read_text()) if bfile.exists() else None
    R = {}
    for run in sorted(set(MAIN + CONTROL + LAW)):
        d = load(run)
        if d is None:
            continue
        assert d["adapter_sha256"] == par[run]["sha256"], run
        hl, tc, sel = d["headline"], d["test_cut"], d["select"]["dev"]
        r = {"S0": hl["S0"], "A1": hl["S8_blind"], "A2": hl["S8_push"], "A3": hl["S8_denoise"], "G": hl["S8_greedy"],
             "A1_set": tc["blind_k8"]["heads"], "G_set": tc["greedy_k8"]["heads"], "A2_set": tc["push_k8"]["heads"],
             "A3_set": tc["denoise_k8"]["heads"],
             "I": hl["index_ratio_of_sums"], "I_median": hl["index_median_ratio"],
             "rcut_parent": par[run]["rcut_end_strict"],
             "R8": {k: hl[k] for k in ("R8_median", "R8_p10", "R8_p90", "R8_share_below_025", "R8_min")},
             "curves": {k: hl[f"curve_{k}"] for k in ("blind", "push", "denoise", "greedy")},
             "A1_half": [hl["S8_blind_half0"], hl["S8_blind_half1"]],
             "F_A1_additive": hl["forecast8_blind"], "A1_sum_single_push": tc["blind_k8"]["sum_single_push32"],
             "A1_push_removed": tc["blind_k8"]["push_removed32"], "G_push_removed": tc["greedy_k8"]["push_removed32"],
             "overlap_A1_G": hl["overlap8_blind_greedy"],
             "wilson": {k: wilson(hl[f"S8_{n}"]) for k, n in (("A1", "blind"), ("A2", "push"), ("A3", "denoise"),
                                                               ("G", "greedy"))},
             "ties_blind": sel["ties_blind"]}
        for k in ("S8_blind_train0", "S8_blind_train1", "S8_greedy_train0", "S8_greedy_train1"):
            if k in hl:
                r[k[3:]] = hl[k]
        o = sel["orders"]
        rb, rq, rd = ({h: i + 1 for i, h in enumerate(o[k])} for k in ("blind", "push", "denoise"))
        # where each greedy pick sits in the one-shot rankings (a dormant backup = a late greedy pick ranked low alone)
        r["greedy_picks"] = [{"head": st["set"][-1], "rank_blind": rb[st["set"][-1]], "rank_push": rq[st["set"][-1]],
                              "rank_denoise": rd[st["set"][-1]], "step_score": st["score"]} for st in sel["greedy"][:8]]
        r["G_picks_outside_blind_top8"] = sum(p["rank_blind"] > 8 for p in r["greedy_picks"])
        # heads greedy needs to push switching under 25% (k* = first k with G S(k) < 0.25) that rank > 8 alone
        ks = next((k + 1 for k, v in enumerate(r["curves"]["greedy"]) if v < CUT), None)
        r["G_kstar"] = ks
        r["G_needed_outside_blind_top8"] = None if ks is None else sum(p["rank_blind"] > 8 for p in r["greedy_picks"][:ks])
        if run in MAIN:
            r["gate"] = {"S0_parent": par[run]["S0_test_strict32"], "G_parent": par[run]["greedy_T1_k8_strict32"],
                         "S0_ok": abs(r["S0"] - par[run]["S0_test_strict32"]) <= TOL + 1e-12,
                         "G_ok": abs(r["G"] - par[run]["greedy_T1_k8_strict32"]) <= TOL + 1e-12,
                         "G_set_equal_parent": set(r["G_set"]) == set(par[run]["greedy_T1_k8_heads"]),
                         "A1_set_equal_expected": set(r["A1_set"]) == EXPECTED_A1[run]}
            r["gate"]["pass"] = r["gate"]["S0_ok"] and r["gate"]["G_ok"]
            r["numerics_range"] = hl.get("A1_numerics_range")
            r["numerics"] = d.get("numerics")
            r["unsettled"] = bool(hl.get("A1_unsettled_by_numerics", False))
            r["clean"] = None if r["unsettled"] else ("miss" if r["A1"] >= CUT else "catch")
            if r["A1"] >= CUT:
                r["reading"] = ("saturation" if r["A2"] < CUT else
                                "OR-like backups" if r["A3"] < CUT else "only re-scoring")
            if run in fc:
                f1 = fc[run]["F1_additive_strict"]
                r["F1"] = {"forecast": f1, "abs_err": abs(f1 - r["A1"]), "side_right": (f1 >= CUT) == (r["A1"] >= CUT)}
                f2 = fc[run]["F2_strict"]
                r["F2"] = {"forecast": f2, "abs_err": abs(f2 - r["A1"]), "side_right": (f2 >= CUT) == (r["A1"] >= CUT)}
        R[run] = r

    out = {"runs": R}
    have = [m for m in MAIN if m in R]
    if len(have) == 3:
        M = [R[m] for m in MAIN]
        clean_miss = sum(r["clean"] == "miss" for r in M)
        miss_if_unsettled = sum(r["clean"] == "miss" or r["unsettled"] for r in M)
        g_all = all(r["G"] < CUT for r in M)
        gate = all(r["gate"]["pass"] for r in M)
        rule3 = None
        if bA1:
            flips = [m for m in MAIN if m in bA1 and (bA1[m]["S8_own_A1"] >= CUT) != (R[m]["A1"] >= CUT)]
            rule3 = {"flips": flips}
            # a flip matters if it changes the clean-miss count across the 2 line
            alt = clean_miss + sum((1 if bA1[m]["S8_own_A1"] >= CUT else -1) for m in flips if R[m]["clean"])
            rule3["changes_count"] = bool(flips) and ((alt >= 2) != (clean_miss >= 2))
        if not gate:
            status, why = "UNCONFIRMED", "rule 2: validity gate failed"
        elif rule3 and rule3["changes_count"]:
            status, why = "UNCONFIRMED", "rule 3: codebases A and B disagree on a side of 25%"
        elif clean_miss < 2 <= miss_if_unsettled:
            status, why = "UNCONFIRMED", "rule 4: unsettled-by-numerics adapters decide"
        elif clean_miss >= 2 and g_all:
            status, why = "CONFIRMED", "rule 5"
        else:
            status, why = "REJECTED", "rule 6"
        if not gate:
            outcome = "unsettled"
        elif clean_miss >= 2 and g_all:
            outcome = "held"
        elif miss_if_unsettled < 2 or not g_all:
            outcome = "failed"
        else:
            outcome = "unsettled"
        out["status"] = {"status_codebase_A": status, "why": why, "clean_misses": clean_miss,
                         "misses_counting_unsettled": miss_if_unsettled, "G_all_below": g_all, "gate_all": gate,
                         "rule3": rule3, "note": "rule 1 (skeptic verdicts) is applied by the room, not here",
                         "prereg_outcome": outcome}
        out["seed_level"] = {k: tint([R[m][k] for m in MAIN]) for k in ("A1", "G", "A2", "A3")}
        out["seed_level"]["gap_A1_minus_G"] = tint([R[m]["A1"] - R[m]["G"] for m in MAIN])
    if all(c in R for c in CONTROL):
        out["control_seed_level"] = {k: tint([R[c][k] for c in CONTROL]) for k in ("A1", "G")}
    # law
    law = [x for x in LAW if x in R and R[x]["S0"] >= 0.75]
    if law:
        rows = []
        for x in law:
            r = R[x]
            obs = r["A1"] >= CUT
            ic, nc = r["I"] >= I_CUT, r["rcut_parent"] >= 0.80
            rows.append({"run": x, "I": r["I"], "survival": r["rcut_parent"], "A1": r["A1"], "G": r["G"],
                         "observed_miss": obs, "index_call_miss": ic, "null_call_miss": nc, "scored": ic != nc,
                         "index_right": ic == obs, "null_right": nc == obs})
        scored = [w for w in rows if w["scored"]]
        lawout = "untested" if not scored else ("lead" if all(w["index_right"] for w in scored) else "against")
        t = [[sum(w["index_call_miss"] and w["observed_miss"] for w in rows),
              sum(w["index_call_miss"] and not w["observed_miss"] for w in rows)],
             [sum((not w["index_call_miss"]) and w["observed_miss"] for w in rows),
              sum((not w["index_call_miss"]) and not w["observed_miss"] for w in rows)]]
        out["law"] = {"n_entered": len(law), "complete": len(law) == len(LAW), "rows": rows,
                      "scored": [w["run"] for w in scored], "outcome": lawout, "table_index_x_observed": t,
                      "fisher_one_sided_p": fisher_greater(t),
                      "spearman_I_vs_A1_minus_G": spearman([w["I"] for w in rows], [w["A1"] - w["G"] for w in rows]),
                      "index_right": sum(w["index_right"] for w in rows), "null_right": sum(w["null_right"] for w in rows)}
    (HERE / "data" / "analysis.json").write_text(json.dumps(out, indent=1))
    write_matrix(out)
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1)[:4000])


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def write_matrix(out):
    R = out["runs"]
    L = ["# Proof matrix — probe-switch-oneshot-audit", "",
         "Written by analyze.py from data/oneshot/<run>.json (codebase A = the parent's kaudit/audit code, fp32 "
         "reference path). S8 = share of the 128 test prompts that still switch (strict32) after cutting 8 heads. "
         "A1 = one-shot by the blind single-head score b(h) (PRIMARY), A2 = one-shot by single-head push q(h), "
         "A3 = one-shot by denoising d(h), G = greedy re-scoring (re-rank after each cut). All rankings on the 64 dev "
         "prompts. N = 200 random 8-head cuts (seed 1000 + j). I = dev ratio-of-sums additivity index over random "
         "8-sets 0-49. Seed unit = adapter (PREREG).", "",
         "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    for m in MAIN:
        if m not in R:
            continue
        r = R[m]
        w = r["wilson"]
        L.append(f"| headline | {m} | A1 one-shot blind top-8 vs G greedy top-8 | none | A1 S8 {f3(r['A1'])} "
                 f"[{f3(w['A1'][0])}, {f3(w['A1'][1])}]; G S8 {f3(r['G'])} [{f3(w['G'][0])}, {f3(w['G'][1])}]; "
                 f"numerics range {r['numerics_range']}; unsettled {r['unsettled']}; clean {r['clean']}; "
                 f"A1 set {r['A1_set']} (= expected {r['gate']['A1_set_equal_expected']}); overlap with G "
                 f"{r['overlap_A1_G']}/8 | data/oneshot/{m}.json |")
        L.append(f"| validity gate | {m} | reproduce parent S0 and G S8 (tol 2/128) | none | S0 {f3(r['S0'])} (parent "
                 f"{f3(r['gate']['S0_parent'])}); G S8 {f3(r['G'])} (parent {f3(r['gate']['G_parent'])}); G set = "
                 f"parent {r['gate']['G_set_equal_parent']}; pass {r['gate']['pass']} | data/oneshot/{m}.json |")
        L.append(f"| mechanism rows | {m} | A2 push / A3 denoise one-shot top-8 | none | A2 S8 {f3(r['A2'])}; "
                 f"A3 S8 {f3(r['A3'])}; reading {r.get('reading', '-')}; G picks ranked > 8 alone (blind): "
                 f"{r['G_picks_outside_blind_top8']}/8; G needs k* = {r['G_kstar']} heads to go under 0.25, of them "
                 f"{r['G_needed_outside_blind_top8']} rank > 8 alone; single blind ranks of G picks "
                 f"{[p['rank_blind'] for p in r['greedy_picks']]} | data/oneshot/{m}.json |")
        L.append(f"| additivity | {m} | dev index I (ratio of sums, 50 random 8-sets) | none | I {f3(r['I'])} "
                 f"(median ratio {f3(r['I_median'])}); A1 set: joint push removed {f3(r['A1_push_removed'])} vs sum "
                 f"of singles {f3(r['A1_sum_single_push'])}; G push removed {f3(r['G_push_removed'])} | "
                 f"data/oneshot/{m}.json |")
        L.append(f"| null | {m} | 200 random 8-head cuts | random cuts | median {f3(r['R8']['R8_median'])}, p10 "
                 f"{f3(r['R8']['R8_p10'])}, p90 {f3(r['R8']['R8_p90'])}, share < 0.25 "
                 f"{f3(r['R8']['R8_share_below_025'])} | data/oneshot/{m}.json |")
        rob = f"dev halves {r['A1_half']}"
        if "blind_train0" in r:
            rob += (f"; other select sets train0/train1: A1 {f3(r['blind_train0'])}/{f3(r['blind_train1'])}, "
                    f"G {f3(r['greedy_train0'])}/{f3(r['greedy_train1'])}")
        L.append(f"| A1 robustness | {m} | A1 ranked on other select prompts | none | {rob} | data/oneshot/{m}.json |")
        if "F1" in r:
            L.append(f"| forecast | {m} | F1 per-prompt additive (frozen) | none | F1 {f3(r['F1']['forecast'])} vs A1 "
                     f"{f3(r['A1'])}; abs err {f3(r['F1']['abs_err'])}; side right {r['F1']['side_right']}; F2 "
                     f"{f3(r['F2']['forecast'])} side right {r['F2']['side_right']} | research/forecast_oneshot.json |")
    for c in CONTROL:
        if c in R:
            r = R[c]
            L.append(f"| control | {c} | same arms | not cut-robust (parent bpda) | survival {f3(r['rcut_parent'])}; "
                     f"A1 S8 {f3(r['A1'])}; G S8 {f3(r['G'])}; A2 {f3(r['A2'])}; A3 {f3(r['A3'])}; I {f3(r['I'])}; "
                     f"N median {f3(r['R8']['R8_median'])} | data/oneshot/{c}.json |")
    for x in out.get("law", {}).get("rows", []):
        if x["run"] in MAIN or x["run"] in CONTROL:
            continue
        L.append(f"| law point | - | {x['run']} | held parent adapter | I {f3(x['I'])}; survival {f3(x['survival'])}; "
                 f"A1 S8 {f3(x['A1'])}; G S8 {f3(x['G'])}; scored {x['scored']} | data/oneshot/{x['run']}.json |")
    L.append("")
    if "seed_level" in out:
        s = out["seed_level"]
        L.append(f"- seed-level: {s['A1'][0]:.3f} [{s['A1'][1]:.3f}, {s['A1'][2]:.3f}] (A1 S8, t-interval over 3 "
                 f"adapters)")
        L.append(f"- seed-level G S8: {s['G'][0]:.3f} [{s['G'][1]:.3f}, {s['G'][2]:.3f}] (t-interval over 3 adapters)")
        g = s["gap_A1_minus_G"]
        L.append(f"- seed-level gap A1 - G: {g[0]:.3f} [{g[1]:.3f}, {g[2]:.3f}] (t-interval over 3 adapters)")
    if "control_seed_level" in out:
        c = out["control_seed_level"]
        L.append(f"- control bpda A1 S8: {c['A1'][0]:.3f} [{c['A1'][1]:.3f}, {c['A1'][2]:.3f}]; G S8 {c['G'][0]:.3f} "
                 f"(t-interval over 3 seeds)")
    if "status" in out:
        L.append(f"- status (codebase A, before skeptic rules 1 and 3): {out['status']['status_codebase_A']} "
                 f"({out['status']['why']}); prereg outcome {out['status']['prereg_outcome']}")
    if "law" in out:
        lw = out["law"]
        L.append(f"- law: outcome {lw['outcome']}; scored {lw['scored']}; n {lw['n_entered']}; index right "
                 f"{lw['index_right']}, survival null right {lw['null_right']}; Fisher one-sided p "
                 f"{lw['fisher_one_sided_p']:.3f}; Spearman I vs A1-G {lw['spearman_I_vs_A1_minus_G']:.3f}")
    (HERE / "proof-matrix.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
