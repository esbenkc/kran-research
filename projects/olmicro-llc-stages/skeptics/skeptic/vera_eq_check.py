"""Vera: checks of the post's two displayed equations.

(1) SGLD update: implemented independently in vera_rrr_walk.py (matches Bruno's RRR numbers: -0.231 vs -0.215).
(2) Small-step identity: for L(w) = L0 + g.(w-w0) + 1/2 (w-w0)^T H (w-w0) and the SGLD update with gamma -> 0,
    E[L(w_t) - L0] = (eps t / 2)(tr H - nbeta |g|^2) + O(eps^2 t^2). Check symbolically (one step, then t steps to
    first order) and by Monte Carlo on a random quadratic in d = 50.
Also: the kept-draw mean of t. losses[t] = L(w_t) with losses[0] = L(w0) (checked on data/llc/main/0.json), kept
indices 100..299 -> tbar = 199.5, not 200.5 (a 0.5% shift).
"""
import json
import numpy as np
import sympy as sp

# --- symbolic: first order in eps, scalar per eigendirection (H diagonalised), drift + diffusion
eps, nb, h, g, t = sp.symbols("epsilon nbeta h g t", positive=True)
# mean displacement after t steps to first order: m_t = -(eps/2) nb g t ; variance: v_t = eps t
m = -(eps / 2) * nb * g * t
v = eps * t
EL = g * m + sp.Rational(1, 2) * h * (v + m ** 2)
first = sp.series(EL, eps, 0, 2).removeO()
target = eps * t / 2 * (h - nb * g ** 2)
print("symbolic first-order E[L - L0] - (eps t/2)(h - nbeta g^2) =", sp.simplify(first - target))

# --- Monte Carlo on a random quadratic
rng = np.random.default_rng(0)
d = 50
Q = rng.standard_normal((d, d))
H = Q @ Q.T / d * 0.5
gvec = rng.standard_normal(d) * 0.05
NB = 82.07
EPS = float(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 1e-6
T = 300
n = 4000
w = np.zeros((n, d))
acc = np.zeros(T)
for s in range(T):
    acc[s] = np.mean(w @ gvec + 0.5 * np.einsum("ni,ij,nj->n", w, H, w))
    grad = gvec + w @ H
    w = w - EPS / 2 * NB * grad + np.sqrt(EPS) * rng.standard_normal((n, d))
ts = np.arange(T)
pred = EPS * ts / 2 * (np.trace(H) - NB * gvec @ gvec)
k = slice(100, 300)
lam_mc = NB * acc[k].mean()
lam_pred_1995 = NB * EPS * 199.5 / 2 * (np.trace(H) - NB * gvec @ gvec)
lam_pred_2005 = NB * EPS * 200.5 / 2 * (np.trace(H) - NB * gvec @ gvec)
print(f"Monte Carlo lambda {lam_mc:.4f}; identity with tbar 199.5: {lam_pred_1995:.4f}; with 200.5: {lam_pred_2005:.4f}")
print(f"max eps*nbeta*h = {EPS*NB*np.linalg.eigvalsh(H).max():.4f} per step; identity needs eps*nbeta*h*t << 1")

d0 = json.load(open("/Users/esben/work/theory-1201-olmicro-llc-stages/kran-research/projects/olmicro-llc-stages/data/llc/main/0.json"))
w0 = d0["walks"][0]
print("losses[0] == L0:", w0["losses"][0] == w0["L0"], "-> kept t = 100..299, mean", np.mean(np.arange(100, 300)))
