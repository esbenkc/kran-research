"""Per-cell PRE-DATA forecast of the frozen RRR gate (PREREG 2(3)), written before calib rrr returns.
Model (no free constants fitted here; b from our parent llc-bias-law, predictions.json fit.L_z.b = 0.6252):
 RRR M=N=3000, H=4700, r=500, unit teacher singular values, loss (kappa/2)||BA-W0||^2, start at special point.
 Hessian at w*: r^2 eigenvalues 2*kappa, r(M+N-2r) eigenvalues kappa (total r(M+N-r)); h_max = 2 kappa = H*.
 Regular part, exact for a Gaussian direction under the discrete Langevin step (contraction 1 - c_i/2):
   reg_i(t) = 1/2 * nbeta h_i/(nbeta h_i + gamma) / (1 - c_i/4) * (1 - (1 - c_i/2)^(2t)),  c_i = eps(nbeta h_i + gamma)
 Singular (null-block) part: llc-bias-law secondary law L_z at equilibrium, lambda0 * Phi(z), Phi(z) = z/(1+z^b)^(1/b),
   z = q M'N'H'/lambda0, q = nbeta k4 / gamma^2, k4 = kappa/2; time-dependence by the spring-only spread:
   z(t) = z * (1 - (1 - eps gamma/2)^(2t))^2   (each null weight's variance relaxes toward 1/gamma).
 Reading = mean over kept draws t = 101..300 of [sum_i reg_i(t) + lambda0 Phi(z(t))]; error = reading/lambda - 1.
Known weaknesses stated before data: the null-block time law ignores the quartic pull (so it is an upper bound on
how fast the null block fills); L_z was fitted on shapes <= 48 wide, here M'N'H' = 2.6e10 (extrapolation)."""
import json, math, numpy as np
M = N = 3000; H = 4700; r = 500; nb = 512 / math.log(512); b = 0.6251521199505523
lam, lam0 = 4_420_000.0, 3_045_000.0; MNH0 = (M - r) * (N - r) * (H - r)
n2, n1 = r * r, r * (M + N - 2 * r)
t = np.arange(101, 301)
def Phi(z): return z / (1 + z ** b) ** (1 / b)
def cell(Hs, g, c):
    kappa = Hs / 2; eps = c / (nb * Hs + g); out = 0.0
    reg = 0.0
    for h, n in ((2 * kappa, n2), (kappa, n1)):
        ci = eps * (nb * h + g)
        reg = reg + n * 0.5 * nb * h / (nb * h + g) / (1 - ci / 4) * (1 - (1 - ci / 2) ** (2 * t))
    z = nb * (kappa / 2) / g ** 2 * MNH0 / lam0
    zt = z * (1 - (1 - eps * g / 2) ** (2 * t)) ** 2
    tot = reg + lam0 * Phi(zt); read = float(np.mean(tot))
    half = abs(float(np.mean(tot[100:])) - float(np.mean(tot[:100]))) / read
    return {"settles_pred": half <= 0.02, "halves_gap": half, "H*": Hs, "gamma": g, "c": c, "eps": eps, "z_eq": z, "eps_gamma_T": eps * g * 300,
            "reg_frac": float(np.mean(reg)) / lam, "null_frac": float(np.mean(lam0 * Phi(zt))) / lam,
            "pred_rel_err": read / lam - 1}
HS = [float(x) for x in np.round(np.logspace(-1, 4, 51), 6)]
cells = [cell(h, g, c) for h in HS for g in (100, 1000, 10000) for c in (0.003, 0.01, 0.03)]
best = {}
for h in HS:
    cs = [x for x in cells if x["H*"] == h and x["settles_pred"]]
    if not cs: best[str(h)] = {"best_cell": None, "best_pred_rel_err": None, "n_settle": 0}; continue
    bx = min(cs, key=lambda x: (abs(x["pred_rel_err"]), x["eps"]))
    best[str(h)] = {"best_cell": (bx["gamma"], bx["c"]), "best_pred_rel_err": bx["pred_rel_err"], "n_settle": len(cs)}
json.dump({"written": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"), "model": __doc__, "cells": cells,
           "best_by_Hstar": best}, open("rrr_forecast.json", "w"), indent=1)
for h in (0.1, 1, 3.16228, 10, 31.6228, 100, 1000, 10000):
    hh = min(HS, key=lambda x: abs(x - h)); bb = best[str(hh)]
    if bb["best_cell"] is None: print(f"H*={hh:9.3f}: no cell predicted to settle"); continue
    print(f"H*={hh:9.3f}: {bb['n_settle']}/9 settle; selected gamma={bb['best_cell'][0]} c={bb['best_cell'][1]} -> pred err {bb['best_pred_rel_err']*100:+.1f}%")
