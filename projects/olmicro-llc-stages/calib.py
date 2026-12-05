"""Phase-0 calibration (Bruno). Frozen in PREREG 2(3) and room posts #35046/#35056/<grid post>.

  hmax : top Hessian eigenvalue of the layer-8+9 loss at grid index 0 (stage1-step0161186) on batch 0,
         30 power-iteration Hessian-vector products -> data/calib/hmax.json
  rrr  : known-answer reduced-rank regression with the parameter count of layers 8+9 (M = N = 3000, H = 4700,
         r = 500), population loss L = (kappa/2) ||BA - W0||_F^2, kappa = h_max(LM) / h_max(RRR, kappa=1), so the top
         Hessian eigenvalue at w* matches the LM; the frozen 9-setting grid x 3 seeds; selection rule applied
         mechanically -> data/calib/rrr_grid.json, data/calib/selected.json

Usage: uv run python calib.py hmax --cache CKPT_DIR ; uv run python calib.py rrr
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import olm
from rrr_lambda import rrr_lambda

OUT = olm.HERE / "data" / "calib"
M, N, H, R = 3000, 3000, 4700, 500
GAMMAS = [100.0, 1000.0, 10000.0]
CS = [0.003, 0.01, 0.03]
STEPS, BURN = 300, 100
SEEDS = [0, 1, 2]


def cmd_hmax(a):
    """PREREG 2(3): H* = max of h_max at grid indices 0, 19, 38 on batch 0 (30 power-iteration HVPs each)."""
    OUT.mkdir(parents=True, exist_ok=True)
    tok = olm.tokenizer()
    ids, used = olm.batch(tok, 0)
    model = olm.build_model()
    g = dict(olm.grid())
    res = {"batch_docs": used, "per_index": {}}
    for i in (0, 19, 38):
        rev = g[i]
        path, sha = olm.fetch(rev, a.cache)
        olm.load_into(model, path)
        t = olm.Tail(model, ids)
        t0 = time.time()
        lam = t.hmax(iters=30, seed=0)
        res["mps_driver_gb_peak_%d" % i] = torch.mps.driver_allocated_memory() / 1e9
        res["per_index"][i] = {"revision": rev, "commit": sha, "rayleigh": lam, "h_max": lam[-1],
                               "rel_change_last5": abs(lam[-1] - lam[-6]) / abs(lam[-1]),
                               "L0_full": t.full_logits_loss, "seconds": time.time() - t0}
        print(i, rev, f"h_max {lam[-1]:.6g} rel_change_last5 {res['per_index'][i]['rel_change_last5']:.3g} "
                      f"L0 {t.full_logits_loss:.4f} ({time.time() - t0:.0f}s)", flush=True)
        del t
        import gc; gc.collect(); torch.mps.empty_cache()
        print("mps driver GB after free", torch.mps.driver_allocated_memory() / 1e9, flush=True)
    res["n_params"] = 28212752
    res["h_max"] = max(v["h_max"] for v in res["per_index"].values())
    (OUT / "hmax.json").write_text(json.dumps(res, indent=1))
    print("H* =", res["h_max"])


def cmd_hmax_grid(a):
    """Frozen sharpness rival row (PREREG 2(2), PRE-DATA AMENDMENT): h_max (30 power-iteration HVPs, seed 0, batch 0)
    at the grid indices given (the even sub-grid, Felix #35182) -> data/sharpness/<idx>.json, resumable."""
    out = olm.HERE / "data" / "sharpness"
    out.mkdir(parents=True, exist_ok=True)
    tok = olm.tokenizer()
    ids, used = olm.batch(tok, 0)
    model = olm.build_model()
    g = dict(olm.grid())
    for i in [int(x) for x in a.only.split(",")]:
        if (out / f"{i}.json").exists():
            continue
        path, sha = olm.fetch(g[i], a.cache)
        olm.load_into(model, path)
        t = olm.Tail(model, ids)
        t0 = time.time()
        lam = t.hmax(iters=30, seed=0)
        rec = {"index": i, "revision": g[i], "commit": sha, "batch_docs": used, "rayleigh": lam, "h_max": lam[-1],
               "rel_change_last5": abs(lam[-1] - lam[-6]) / abs(lam[-1]), "L0_full": t.full_logits_loss,
               "seconds": time.time() - t0, "mps_driver_gb": torch.mps.driver_allocated_memory() / 1e9}
        (out / f"{i}.json").write_text(json.dumps(rec))
        print(f"[{time.strftime('%H:%M:%S')}] sharp idx {i} h_max {lam[-1]:.4f} rel5 {rec['rel_change_last5']:.2g} "
              f"({rec['seconds']:.0f}s, mps {rec['mps_driver_gb']:.2f} GB)", flush=True)
        del t
        import gc; gc.collect(); torch.mps.empty_cache()


def cmd_trace_grid(a):
    """Iris #35189 / Felix #35191 reported row: per index, 10 Rademacher Hutchinson probes (seed 0) of tr H of the
    layer-8+9 loss at w0 on batch 0, plus the full-batch gradient norm |g|^2 -> data/trace/<idx>.json (per-probe values)."""
    out = olm.HERE / "data" / "trace"
    out.mkdir(parents=True, exist_ok=True)
    tok = olm.tokenizer()
    ids, used = olm.batch(tok, 0)
    model = olm.build_model()
    g = dict(olm.grid())
    for i in [int(x) for x in a.only.split(",")]:
        if (out / f"{i}.json").exists():
            continue
        path, sha = olm.fetch(g[i], a.cache)
        olm.load_into(model, path)
        t = olm.Tail(model, ids)
        t.reset()
        t0 = time.time()
        gr = torch.autograd.grad(t.loss(), t.params)
        g2 = float(sum((x.double() ** 2).sum() for x in [y.cpu() for y in gr]))
        gen = torch.Generator(device="cpu").manual_seed(0)
        probes = []
        for _ in range(a.probes):
            v = [(torch.randint(0, 2, p.shape, generator=gen) * 2 - 1).float().to(olm.DEV) for p in t.params]
            grc = torch.autograd.grad(t.loss(), t.params, create_graph=True)
            hv = torch.autograd.grad(sum((x * y).sum() for x, y in zip(grc, v)), t.params)
            probes.append(float(sum((x * y).sum() for x, y in zip(hv, v))))
        tr = float(np.mean(probes)); se = float(np.std(probes, ddof=1) / math.sqrt(len(probes)))
        rec = {"index": i, "revision": g[i], "commit": sha, "batch_docs": used, "trace_probes": probes, "trace": tr,
               "trace_se": se, "grad_norm2": g2, "nbeta": olm.NBETA, "trace_minus_nbeta_g2": tr - olm.NBETA * g2,
               "seconds": time.time() - t0}
        (out / f"{i}.json").write_text(json.dumps(rec))
        print(f"[{time.strftime('%H:%M:%S')}] trace idx {i} trH {tr:.1f} se {se:.1f} |g|2 {g2:.4g} "
              f"({rec['seconds']:.0f}s)", flush=True)
        del t
        import gc; gc.collect(); torch.mps.empty_cache()


def teacher(seed=0):
    g = np.random.default_rng([seed, 7])
    U, _ = np.linalg.qr(g.standard_normal((N, R)))
    V, _ = np.linalg.qr(g.standard_normal((M, R)))
    A = torch.zeros(H, M); B = torch.zeros(N, H)
    A[:R] = torch.tensor(V.T, dtype=torch.float32); B[:, :R] = torch.tensor(U, dtype=torch.float32)
    return A.to(olm.DEV), B.to(olm.DEV)


def rrr_hmax(A0, B0, iters=30):
    """Power iteration for the top Hessian eigenvalue of (1/2)||BA - W0||^2 at w*: H[dA,dB] = ||dB A0 + B0 dA||^2."""
    g = torch.Generator(device=olm.DEV).manual_seed(0)
    dA = torch.randn(A0.shape, generator=g, device=olm.DEV); dB = torch.randn(B0.shape, generator=g, device=olm.DEV)
    lam = []
    for _ in range(iters):
        nv = torch.sqrt((dA ** 2).sum() + (dB ** 2).sum()); dA, dB = dA / nv, dB / nv
        J = dB @ A0 + B0 @ dA                                       # Gauss-Newton = exact Hessian at a zero-loss point
        hA, hB = B0.T @ J, J @ A0.T
        lam.append(float((hA * dA).sum() + (hB * dB).sum()))
        dA, dB = hA, hB
    return lam


def walk(A0, B0, W0, kappa, eps, gamma, nbeta, steps, seed):
    g = torch.Generator(device=olm.DEV).manual_seed(int(seed))
    A, B = A0.clone(), B0.clone()
    sq = math.sqrt(eps)
    out = []
    for t in range(steps):
        D = B @ A - W0
        out.append(0.5 * kappa * (D ** 2).sum())
        gA, gB = kappa * (B.T @ D), kappa * (D @ A.T)
        A = A - (eps / 2) * (nbeta * gA + gamma * (A - A0)) + sq * torch.randn(A.shape, generator=g, device=olm.DEV)
        B = B - (eps / 2) * (nbeta * gB + gamma * (B - B0)) + sq * torch.randn(B.shape, generator=g, device=olm.DEV)
    return torch.stack(out).cpu().tolist()


def cmd_rrr(a):
    hm = json.loads((OUT / "hmax.json").read_text())
    h_lm = hm["h_max"]
    A0, B0 = teacher()
    W0 = B0 @ A0
    h1 = rrr_hmax(A0, B0)
    kappa = h_lm / h1[-1]
    lam_true = float(rrr_lambda(M, N, H, R))
    nb = olm.NBETA
    print(f"h_lm {h_lm:.4g}  h_rrr(kappa=1) {h1[-1]:.4g}  kappa {kappa:.4g}  lambda_true {lam_true}", flush=True)
    rows = []
    for gamma in GAMMAS:
        for c in CS:
            eps = c / (nb * h_lm + gamma)
            for sd in SEEDS:
                t0 = time.time()
                losses = walk(A0, B0, W0, kappa, eps, gamma, nb, STEPS, sd)
                st = olm.llc_stats(0.0, losses, nb, BURN)
                st.update({"gamma": gamma, "c": c, "eps": eps, "seed": sd, "rel_err": st["lambda_hat"] / lam_true - 1,
                           "seconds": time.time() - t0, "trace_block10": [float(np.mean(losses[i:i + 10]))
                                                                         for i in range(0, STEPS, 10)]})
                rows.append(st)
                print(f"gamma {gamma:g} c {c:g} eps {eps:.3g} seed {sd}: lambda_hat {st['lambda_hat']:.6g} "
                      f"err {st['rel_err']:+.4f} gap {st['settle_gap']:.4f} settled {st['settled']} "
                      f"({st['seconds']:.0f}s)", flush=True)
    # selection rule (room post, before the grid ran): among settings whose 3 seed walks all settle, the smallest
    # |mean relative error over the 3 seeds|; ties: the smaller eps. Pass iff that error <= 10%.
    sets = {}
    for r in rows:
        sets.setdefault((r["gamma"], r["c"]), []).append(r)
    summ = []
    for (gamma, c), rs in sets.items():
        summ.append({"gamma": gamma, "c": c, "eps": rs[0]["eps"], "all_settled": all(r["settled"] for r in rs),
                     "mean_rel_err": float(np.mean([r["rel_err"] for r in rs])),
                     "seed_rel_err": [r["rel_err"] for r in rs]})
    ok = [s for s in summ if s["all_settled"]]
    sel = min(ok, key=lambda s: (abs(s["mean_rel_err"]), s["eps"])) if ok else None
    # reported-row fallback (room post before the grid finished): if no setting settles, the smallest |mean error|
    # over all 9 settings, ties the smaller eps. Used only for gate-fail reported rows, never for the status.
    fb = min(summ, key=lambda s: (abs(s["mean_rel_err"]) if np.isfinite(s["mean_rel_err"]) else 1e9, s["eps"]))
    res = {"M": M, "N": N, "H": H, "r": R, "n_params": H * (M + N), "lambda_true": lam_true, "nbeta": nb,
           "h_lm": h_lm, "h_rrr_kappa1": h1, "kappa": kappa, "steps": STEPS, "burn": BURN, "rows": rows,
           "settings": summ, "selected": sel, "fallback": fb, "gate_pass": bool(sel and abs(sel["mean_rel_err"]) <= 0.10)}
    (OUT / "rrr_grid.json").write_text(json.dumps(res, indent=1))
    (OUT / "selected.json").write_text(json.dumps({"selected": sel, "fallback": fb, "gate_pass": res["gate_pass"], "nbeta": nb,
                                                   "steps": STEPS, "burn": BURN}, indent=1))
    print("SELECTED", json.dumps(sel), "GATE_PASS", res["gate_pass"])


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("hmax"); h.add_argument("--cache", required=True)
    sp.add_parser("rrr")
    tg = sp.add_parser("trace-grid"); tg.add_argument("--cache", required=True); tg.add_argument("--only", required=True)
    tg.add_argument("--probes", type=int, default=10)
    hg = sp.add_parser("hmax-grid"); hg.add_argument("--cache", required=True); hg.add_argument("--only", required=True)
    a = ap.parse_args()
    {"hmax": cmd_hmax, "rrr": cmd_rrr, "hmax-grid": cmd_hmax_grid, "trace-grid": cmd_trace_grid}[a.cmd](a)


if __name__ == "__main__":
    main()
