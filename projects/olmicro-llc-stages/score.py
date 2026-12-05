"""Mechanical scoring of PREREG 2(3)-2(7) (Bruno). Reads data/evals/ckpt/*.json, data/llc/<tag>/*.json,
data/calib/*.json, data/ai2/; writes results/analysis.json (keys of figures/build_main.py), results/curves.csv,
results/skills.csv. No choices are made here that the frozen rule does not make.

Usage: uv run python score.py [--evals-only]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

import evals
import olm

D = olm.HERE / "data"
RES = olm.HERE / "results"
POS = list(range(1, 38))            # change-point positions 1..37
N = 39


def valid_sets():
    return [s for s in itertools.combinations(POS, 3) if all(abs(a - b) >= 2 for a, b in itertools.combinations(s, 2))]


VALID = valid_sets()                # 6,545 sets


def hits(cps, E):
    return sum(any(abs(c - e) <= 1 for e in E) for c in cps)


def null_pmf(E):
    h = np.array([hits(s, E) for s in VALID])
    return {k: float((h == k).mean()) for k in range(4)}


def p_of(h, pmf):
    return float(sum(v for k, v in pmf.items() if k >= h))


def change_points(x):
    """3 largest |2nd difference| on raw values at 1..37, non-maximum suppression (drop i-1, i+1 of each pick)."""
    x = np.asarray(x, float)
    d = {i: abs(x[i + 1] - 2 * x[i] + x[i - 1]) for i in POS}
    out, banned = [], set()
    for i in sorted(POS, key=lambda j: (-d[j], j)):
        if i in banned:
            continue
        out.append(i); banned |= {i - 1, i, i + 1}
        if len(out) == 3:
            break
    return sorted(out), {i: float(v) for i, v in d.items()}


def emergence(acc, thr):
    """Smallest i in 1..36 with acc(i), acc(i+1), acc(i+2) all >= thr; None if never."""
    for i in range(1, 37):
        if all(acc[j] >= thr for j in (i, i + 1, i + 2)):
            return i
    return None


def load_evals():
    out = {}
    for p in (D / "evals" / "ckpt").glob("*.json"):
        r = json.loads(p.read_text()); out[r["index"]] = r
    return out


def ai2_base_top():
    base, top = {}, {}
    for task, stem in evals.TASKS:
        docs = [r["doc_id"] for r in evals.subsample(stem)]
        for stage, dst in (("pretrain", base), ("midtrain", top)):
            ai = evals.ai2_instances(stem, stage)
            dst[task] = float(np.mean([ai[d]["instance_metrics"]["accuracy"]["logprob"] for d in docs]))
    return base, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals-only", action="store_true")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    ev = load_evals()
    tasks = [t for t, _ in evals.TASKS]
    base, top = ai2_base_top()
    thr = {t: (base[t] + top[t]) / 2 for t in tasks}
    res = {"grid": [{"i": i, "step": (0 if i == 0 else i * 1000), "rev": r} for i, r in olm.grid() if i < N],
           "base": base, "top": top, "thr": thr, "n_eval_ckpts": len(ev)}
    # evaluation gate (2(3)): idx 0 = stage1-step0161186, idx 39 = stage2-step0038147
    gate_rows = []
    for i, ref in ((0, base), (39, top)):
        if i in ev:
            for t in tasks:
                gate_rows.append({"index": i, "task": t, "ours": ev[i]["acc"][t], "ai2": ref[t],
                                  "diff": ev[i]["acc"][t] - ref[t], "ok": abs(ev[i]["acc"][t] - ref[t]) <= 0.03 + 1e-12})
    res["eval_gate"] = gate_rows
    res["eval_gate_pass"] = bool(len(gate_rows) == 16 and all(r["ok"] for r in gate_rows))
    have = all(i in ev for i in range(N))
    res["skills"] = {t: [{"i": i, "acc": ev[i]["acc"][t]} for i in range(N) if i in ev] for t in tasks}
    res["loss"] = [{"i": i, "value": ev[i]["loss_batch0"]} for i in range(N) if i in ev]
    res["loss_batch1"] = [{"i": i, "value": ev[i]["loss_batch1"]} for i in range(N) if i in ev]
    res["wnorm"] = [{"i": i, "value": ev[i]["wnorm_tail"]} for i in range(N) if i in ev]
    with open(RES / "skills.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["index", "revision", *tasks, "loss_batch0", "loss_batch1", "wnorm_tail"])
        for i in sorted(ev):
            w.writerow([i, ev[i]["revision"], *[f"{ev[i]['acc'][t]:.4f}" for t in tasks],
                        f"{ev[i]['loss_batch0']:.6f}", f"{ev[i]['loss_batch1']:.6f}", f"{ev[i]['wnorm_tail']:.6f}"])
    if not have:
        print(json.dumps({k: res[k] for k in ("eval_gate_pass", "n_eval_ckpts")}))
        (RES / "analysis_partial.json").write_text(json.dumps(res, indent=1))
        return
    acc = {t: {i: ev[i]["acc"][t] for i in range(N)} for t in tasks}
    em = {t: emergence(acc[t], thr[t]) for t in tasks}
    E = sorted({e for e in em.values() if e is not None})
    res["emergence"] = em
    res["events"] = [{"task": t, "i": e} for t, e in em.items() if e is not None]
    res["E"] = E
    pmf = null_pmf(E) if E else {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0}
    hmax_reach = max(hits(s, E) for s in VALID) if E else 0
    res["null_pmf"] = {str(k): v for k, v in pmf.items()}
    res["h_reach_max"] = hmax_reach
    res["p_at_reach_max"] = p_of(hmax_reach, pmf) if E else 1.0
    res["viable"] = bool(E) and res["p_at_reach_max"] < 0.05
    res["h_need"] = next((h for h in range(1, 4) if p_of(h, pmf) < 0.05), None) if E else None
    res["coverage_f"] = float(np.mean([any(abs(i - e) <= 1 for e in E) for i in POS])) if E else 0.0
    # threshold sensitivity rows
    sens = {}
    for frac in (1 / 3, 2 / 3):
        em2 = {t: emergence(acc[t], base[t] + frac * (top[t] - base[t])) for t in tasks}
        sens[f"{frac:.3f}"] = {"emergence": em2, "E": sorted({e for e in em2.values() if e is not None})}
    res["threshold_sensitivity"] = sens
    # rivals that need no SGLD
    lo = [ev[i]["loss_batch0"] for i in range(N)]
    cp_loss, d_loss = change_points(lo)
    res["cp_loss"], res["h_loss"] = cp_loss, hits(cp_loss, E)
    res["p_loss"] = p_of(res["h_loss"], pmf)
    wn = [ev[i]["wnorm_tail"] for i in range(N)]
    cp_w, _ = change_points(wn)
    res["cp_wnorm"], res["h_wnorm"] = cp_w, hits(cp_w, E)
    l1 = [ev[i]["loss_batch1"] for i in range(N)]
    cp_l1, _ = change_points(l1)
    res["cp_loss_batch1"], res["h_loss_batch1"] = cp_l1, hits(cp_l1, E)
    res["jump_loss"] = int(1 + np.argmax(np.abs(np.diff(lo))))
    calib = json.loads((D / "calib" / "selected.json").read_text()) if (D / "calib" / "selected.json").exists() else {}
    res["gate_rrr_pass"] = bool(calib.get("gate_pass"))
    if a.evals_only:
        (RES / "analysis_evals.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("eval_gate_pass", "emergence", "E", "viable", "h_reach_max",
                                               "p_at_reach_max", "h_need", "coverage_f", "null_pmf", "cp_loss",
                                               "h_loss", "p_loss")}, indent=1))
        return
    # LLC
    llc = {}
    for p in (D / "llc" / a.tag).glob("*.json"):
        r = json.loads(p.read_text()); llc[r["index"]] = r
    complete = all(i in llc and len(llc[i]["lambda"]) == 3 for i in range(N))
    settled_all = complete and all(all(llc[i]["settled"]) for i in range(N))
    res["llc"] = [{"i": i, "chains": llc[i]["lambda"], "mean": float(np.mean(llc[i]["lambda"]))}
                  for i in range(N) if i in llc]
    res["llc_complete"], res["llc_settled_all"] = complete, settled_all
    res["n_reruns"] = sum(1 for i in llc for w in llc[i]["walks"] if w["rerun"] is not None)
    res["status"] = "UNCONFIRMED"
    if complete:
        lam = np.array([llc[i]["lambda"] for i in range(N)])       # (39, 3)
        mean = lam.mean(1)
        cp_llc, d_llc = change_points(mean)
        res["cp_llc"], res["h_llc"] = cp_llc, hits(cp_llc, E)
        res["p_llc"] = p_of(res["h_llc"], pmf)
        res["jump_llc"] = int(1 + np.argmax(np.abs(np.diff(mean))))
        res["lead_lag"] = [{"cp": c, "nearest_e": min(E, key=lambda e: abs(c - e)),
                            "lag": c - min(E, key=lambda e: abs(c - e))} for c in cp_llc] if E else []
        per = []
        for s in range(3):
            c, _ = change_points(lam[:, s]); per.append({"seed": s, "cp": c, "h": hits(c, E), "p": p_of(hits(c, E), pmf)})
        res["per_seed"] = per
        hs = np.array([q["h"] for q in per], float)
        from scipy import stats
        half = stats.t.ppf(0.975, 2) * hs.std(ddof=1) / math.sqrt(3) if hs.std() > 0 else 0.0
        res["seed_level"] = {"mean_h": float(hs.mean()), "lo": float(hs.mean() - half), "hi": float(hs.mean() + half)}
        sd = np.sqrt(np.mean(lam[1:38].std(1, ddof=1) ** 2)) / math.sqrt(3)
        res["sigma_pooled_mean"] = float(sd)
        res["trend_span"] = float(mean[38] - mean[0])
        # Hoogland et al. row: sign changes of d lambda_bar / d log(step), index 0 (step 0) left out
        steps = np.array([i * 1000 for i in range(1, N)], float)
        sl = np.diff(mean[1:]) / np.diff(np.log(steps))
        res["hoogland_idx"] = [int(i + 2) for i in range(len(sl) - 1) if np.sign(sl[i]) != np.sign(sl[i + 1])]
        res["hoogland_hits"] = hits(res["hoogland_idx"], E)
        pw = D / "power.json"
        res["power"] = json.loads(pw.read_text()) if pw.exists() else None
        ok_gate = res["eval_gate_pass"] and res["gate_rrr_pass"] and settled_all
        if ok_gate and res["viable"]:
            if res["p_llc"] < 0.05 and res["h_llc"] > res["h_loss"]:
                res["status"] = "CONFIRMED"
            elif res["power"] is not None:
                pstep, pkink = res["power"].get("step"), res["power"].get("kink")
                res["status"] = "REJECTED" if (pstep is not None and pkink is not None and pstep >= 0.5
                                               and pkink >= 0.5) else "UNCONFIRMED"
            else:
                res["status"] = "UNCONFIRMED (power check pending)"
        with open(RES / "curves.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["index", "step", "lambda_s0", "lambda_s1", "lambda_s2", "lambda_mean",
                                           "loss_batch0", "wnorm_tail", "d2_llc", "d2_loss"])
            for i in range(N):
                w.writerow([i, 0 if i == 0 else i * 1000, *[f"{x:.6f}" for x in lam[i]], f"{mean[i]:.6f}",
                            f"{lo[i]:.6f}", f"{wn[i]:.6f}", f"{d_llc.get(i, float('nan')):.6f}",
                            f"{d_loss.get(i, float('nan')):.6f}"])
    res["gate_pass"] = bool(res["eval_gate_pass"] and res["gate_rrr_pass"] and res.get("llc_settled_all", False))
    (RES / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res.get(k) for k in ("status", "gate_pass", "viable", "E", "cp_llc", "h_llc", "p_llc",
                                               "cp_loss", "h_loss", "p_loss", "per_seed", "seed_level")}, indent=1))


if __name__ == "__main__":
    main()
