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


def valid_sets(pos=None):
    """All 3-sets of change-point positions whose pairs are >= 2 grid steps apart (pos = interior grid indices)."""
    pos = POS if pos is None else pos
    return [s for s in itertools.combinations(range(len(pos)), 3)
            if all(abs(a - b) >= 2 for a, b in itertools.combinations(s, 2))]


VALID = [tuple(POS[j] for j in s) for s in valid_sets()]        # 6,545 sets on the full grid


def hits(cps, E, w=1):
    """Hit: |c - e| <= w (w = one grid interval in full-grid index units: 1, or 2 on the even sub-grid)."""
    return sum(any(abs(c - e) <= w for e in E) for c in cps)


def null_pmf(E, valid=None, w=1):
    valid = VALID if valid is None else valid
    h = np.array([hits(s, E, w) for s in valid])
    return {k: float((h == k).mean()) for k in range(4)}


def p_of(h, pmf):
    return float(sum(v for k, v in pmf.items() if k >= h))


def change_points(x, grid=None):
    """3 largest |2nd difference| on raw values at the interior grid points, non-maximum suppression (drop the grid
    neighbours of each pick). x is indexed by full-grid index; grid = the (sorted) indices used (default 0..38)."""
    grid = list(range(N)) if grid is None else list(grid)
    x = np.asarray(x, float)
    d = {grid[k]: abs(x[grid[k + 1]] - 2 * x[grid[k]] + x[grid[k - 1]]) for k in range(1, len(grid) - 1)}
    pos = list(d)
    out, banned = [], set()
    for i in sorted(pos, key=lambda j: (-d[j], j)):
        if i in banned:
            continue
        k = grid.index(i)
        out.append(i); banned |= {grid[k - 1], i, grid[k + 1]}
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
    sens = {}
    for frac in (1 / 3, 2 / 3):
        em2 = {t: emergence(acc[t], base[t] + frac * (top[t] - base[t])) for t in tasks}
        sens[f"{frac:.3f}"] = {"emergence": em2, "E": sorted({e for e in em2.values() if e is not None})}
    res["threshold_sensitivity"] = sens
    calib = json.loads((D / "calib" / "selected.json").read_text()) if (D / "calib" / "selected.json").exists() else {}
    res["gate_rrr_pass"] = bool(calib.get("gate_pass"))
    # LLC files decide the grid: full 0..38 if all 39 indices have 3 walks, else the even sub-grid if complete
    # (DEVIATIONS REPORTED ROW, Felix #35122); the rivals and the null use the SAME grid.
    llc = {}
    if not a.evals_only:
        for p in (D / "llc" / a.tag).glob("*.json"):
            r = json.loads(p.read_text()); llc[r["index"]] = r
    ok = lambda i: i in llc and len(llc[i]["lambda"]) == 3          # noqa: E731
    if all(ok(i) for i in range(N)):
        G, wnd, res["grid_used"] = list(range(N)), 1, "full (0..38, 1,000-step spacing)"
    elif all(ok(i) for i in range(0, N, 2)):
        G, wnd, res["grid_used"] = list(range(0, N, 2)), 2, "even sub-grid (0,2,...,38, 2,000-step spacing)"
    else:
        G, wnd, res["grid_used"] = list(range(N)), 1, "full (LLC incomplete)"
    pos = G[1:-1]
    valid = [tuple(pos[j] for j in t) for t in valid_sets(pos)]
    res["grid_indices"], res["hit_window"], res["n_valid_sets"] = G, wnd, len(valid)
    pmf = null_pmf(E, valid, wnd) if E else {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0}
    reach = max(hits(t, E, wnd) for t in valid) if E else 0
    res["null_pmf"] = {str(k): v for k, v in pmf.items()}
    res["h_reach_max"] = reach
    res["p_at_reach_max"] = p_of(reach, pmf) if E else 1.0
    res["viable"] = bool(E) and res["p_at_reach_max"] < 0.05
    res["h_need"] = next((h for h in range(1, 4) if p_of(h, pmf) < 0.05), None) if E else None
    res["coverage_f"] = float(np.mean([any(abs(i - e) <= wnd for e in E) for i in pos])) if E else 0.0
    rng = np.random.default_rng(0)
    mc = [hits(valid[j], E, wnd) for j in rng.integers(0, len(valid), 10000)] if E else [0]
    res["null_mc_10k"] = {str(k): float(np.mean(np.array(mc) == k)) for k in range(4)}
    lo = [ev[i]["loss_batch0"] for i in range(N)]
    wn = [ev[i]["wnorm_tail"] for i in range(N)]
    l1 = [ev[i]["loss_batch1"] for i in range(N)]
    cp_loss, d_loss = change_points(lo, G)
    res["cp_loss"], res["h_loss"] = cp_loss, hits(cp_loss, E, wnd)
    res["p_loss"] = p_of(res["h_loss"], pmf)
    cp_w, _ = change_points(wn, G)
    res["cp_wnorm"], res["h_wnorm"] = cp_w, hits(cp_w, E, wnd)
    cp_l1, _ = change_points(l1, G)
    res["cp_loss_batch1"], res["h_loss_batch1"] = cp_l1, hits(cp_l1, E, wnd)
    res["jump_loss"] = int(G[1 + int(np.argmax(np.abs(np.diff([lo[i] for i in G]))))])
    if a.evals_only:
        (RES / "analysis_evals.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("eval_gate_pass", "emergence", "E", "viable", "h_reach_max",
                                               "p_at_reach_max", "h_need", "coverage_f", "null_pmf", "cp_loss",
                                               "h_loss", "p_loss", "cp_wnorm", "h_wnorm")}, indent=1))
        return
    res["llc"] = [{"i": i, "chains": llc[i]["lambda"], "mean": float(np.mean(llc[i]["lambda"]))}
                  for i in range(N) if ok(i)]
    res["llc_complete"] = all(ok(i) for i in G)
    walks = [w for i in G if ok(i) for w in llc[i]["walks"]]
    res["walks_settled"] = f"{sum(w['settled'] for w in walks)}/{len(walks)}"
    res["llc_settled_all"] = bool(walks) and all(w["settled"] for w in walks)
    res["settle_gap_median"] = float(np.median([w["settle_gap"] for w in walks])) if walks else None
    res["dmax_max"] = float(max(w["dmax"] for w in walks)) if walks else None
    res["status"] = "UNCONFIRMED"
    lam = np.full((N, 3), np.nan)
    for i in range(N):
        if ok(i):
            lam[i] = llc[i]["lambda"]
    mean = lam.mean(1)
    d_llc = {}
    if res["llc_complete"]:
        cp_llc, d_llc = change_points(mean, G)
        res["cp_llc"], res["h_llc"] = cp_llc, hits(cp_llc, E, wnd)
        res["p_llc"] = p_of(res["h_llc"], pmf)
        res["jump_llc"] = int(G[1 + int(np.argmax(np.abs(np.diff([mean[i] for i in G]))))])
        res["lead_lag"] = [{"cp": c, "nearest_e": min(E, key=lambda e: abs(c - e)),
                            "lag": c - min(E, key=lambda e: abs(c - e))} for c in cp_llc] if E else []
        per = []
        for sd in range(3):
            c, _ = change_points(lam[:, sd], G)
            per.append({"seed": sd, "cp": c, "h": hits(c, E, wnd), "p": p_of(hits(c, E, wnd), pmf)})
        res["per_seed"] = per
        hs = np.array([q["h"] for q in per], float)
        from scipy import stats
        half = float(stats.t.ppf(0.975, 2) * hs.std(ddof=1) / math.sqrt(3)) if hs.std() > 0 else 0.0
        res["seed_level"] = {"mean_h": float(hs.mean()), "lo": float(hs.mean() - half), "hi": float(hs.mean() + half)}
        res["sigma_pooled_mean"] = float(np.sqrt(np.mean(lam[pos].std(1, ddof=1) ** 2)) / math.sqrt(3))
        res["trend_span"] = float(mean[G[-1]] - mean[G[0]])
        # Hoogland et al. row: sign changes of d lambda_bar / d log(step) along G, index 0 (step 0) left out
        g1 = [i for i in G if i > 0]
        sl = np.diff([mean[i] for i in g1]) / np.diff(np.log([i * 1000.0 for i in g1]))
        res["hoogland_idx"] = [int(g1[k + 1]) for k in range(len(sl) - 1) if np.sign(sl[k]) != np.sign(sl[k + 1])]
        res["hoogland_hits"] = hits(res["hoogland_idx"], E, wnd)
        # sharpness rival row (frozen 2(2)): h_max per grid index, same change-point + hit rule; plus Tove #35184:
        # Pearson r of LLC mean vs h_max on levels and on first differences along G
        sh = {}
        for p in (D / "sharpness").glob("*.json"):
            q = json.loads(p.read_text()); sh[q["index"]] = q["h_max"]
        if all(i in sh for i in G):
            hv = np.full(N, np.nan)
            for i in G:
                hv[i] = sh[i]
            res["hmax"] = [{"i": i, "value": float(hv[i])} for i in G]
            res["cp_hmax"], _ = change_points(hv, G)
            res["h_hmax"] = hits(res["cp_hmax"], E, wnd)
            res["p_hmax"] = p_of(res["h_hmax"], pmf)
            lm, hm_ = np.array([mean[i] for i in G]), np.array([hv[i] for i in G])
            res["r_llc_hmax_levels"] = float(np.corrcoef(lm, hm_)[0, 1])
            res["r_llc_hmax_diffs"] = float(np.corrcoef(np.diff(lm), np.diff(hm_))[0, 1])
            lo_g = np.array([lo[i] for i in G])
            res["r_llc_loss_levels"] = float(np.corrcoef(lm, lo_g)[0, 1])
            res["r_llc_loss_diffs"] = float(np.corrcoef(np.diff(lm), np.diff(lo_g))[0, 1])
        tr = {}
        for p in (D / "trace").glob("*.json"):
            q = json.loads(p.read_text()); tr[q["index"]] = q
        if all(i in tr for i in G):
            res["trace"] = [{"i": i, "trace": tr[i]["trace"], "se": tr[i]["trace_se"], "grad_norm2": tr[i]["grad_norm2"],
                             "trace_minus_nbeta_g2": tr[i]["trace_minus_nbeta_g2"]} for i in G]
            lm = np.array([mean[i] for i in G])
            tv = np.array([tr[i]["trace_minus_nbeta_g2"] for i in G])
            res["r_llc_trace_levels"] = float(np.corrcoef(lm, tv)[0, 1])
            res["r_llc_trace_diffs"] = float(np.corrcoef(np.diff(lm), np.diff(tv))[0, 1])
        pw = D / "power.json"
        res["power"] = json.loads(pw.read_text()) if pw.exists() else None
        if res["eval_gate_pass"] and res["gate_rrr_pass"] and res["llc_settled_all"] and res["viable"] and wnd == 1:
            if res["p_llc"] < 0.05 and res["h_llc"] > res["h_loss"]:
                res["status"] = "CONFIRMED"
            elif res["power"] is not None and min(res["power"].get("step", 0), res["power"].get("kink", 0)) >= 0.5:
                res["status"] = "REJECTED"
    with open(RES / "curves.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["index", "step", "on_grid", "lambda_s0", "lambda_s1", "lambda_s2", "lambda_mean",
                                       "loss_batch0", "loss_batch1", "wnorm_tail", "d2_llc", "d2_loss"])
        for i in range(N):
            w.writerow([i, 0 if i == 0 else i * 1000, int(i in G), *[f"{x:.6f}" for x in lam[i]], f"{mean[i]:.6f}",
                        f"{lo[i]:.6f}", f"{l1[i]:.6f}", f"{wn[i]:.6f}", f"{d_llc.get(i, float('nan')):.6f}",
                        f"{d_loss.get(i, float('nan')):.6f}"])
    res["gate_pass"] = bool(res["eval_gate_pass"] and res["gate_rrr_pass"] and res.get("llc_settled_all", False))
    (RES / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res.get(k) for k in ("status", "grid_used", "gate_pass", "viable", "E", "cp_llc", "h_llc",
                                               "p_llc", "cp_loss", "h_loss", "p_loss", "per_seed", "seed_level",
                                               "walks_settled")}, indent=1))


if __name__ == "__main__":
    main()
