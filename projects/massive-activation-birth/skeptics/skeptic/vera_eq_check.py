"""Vera: numeric checks of the post's math.
(1) random-direction near-boundary share: cos^2 ~ Beta(1/2, (d-1)/2) for a uniform direction, so
    P(|cos| < 0.5/sqrt(d)) = I_{0.25/d}(1/2, (d-1)/2) -> P(|Z| < 0.5) = 0.3829 as d grows.
(2) peri-norm bound: RMSNorm output coordinates satisfy |y_j|/rms(y) <= sqrt(d) (equality for one-hot y).
(3) one-hot limit: u = c e_k (no bias) gives |w.u|/(|w||u|) = |w_k|/|w|, independent of c."""
import numpy as np, sympy as sp
from scipy.special import betainc
from scipy.stats import norm
for d in (640, 768, 3072):
    print("d=%d exact %.5f" % (d, betainc(0.5, (d - 1) / 2, 0.25 / d)))
print("limit P(|Z|<0.5) = %.5f" % (2 * norm.cdf(0.5) - 1))
rng = np.random.default_rng(0); W = rng.normal(size=(3072, 768)); u = rng.normal(size=(4000, 768))
c = np.abs(u @ W.T) / (np.linalg.norm(u, axis=1)[:, None] * np.linalg.norm(W, axis=1)[None])
print("MC d=768: %.5f" % (c < 0.5 / np.sqrt(768)).mean())
# (2) symbolic: max_j y_j^2 <= sum y^2 = d * rms^2  =>  |y_j|/rms <= sqrt(d)
d_, r = sp.symbols("d r", positive=True)
print("bound check (one-hot attains):", sp.simplify(sp.sqrt(d_ * r**2) / r))
y = np.zeros(640); y[609] = 3.0; print("one-hot |y_j|/rms =", abs(y).max() / np.sqrt((y**2).mean()), "sqrt(640) =", np.sqrt(640))
# (3)
w = rng.normal(size=768); k = 100
for cc in (0.1, 25.3, 1e4):
    uu = np.zeros(768); uu[k] = cc
    assert np.isclose(abs(w @ uu) / (np.linalg.norm(w) * np.linalg.norm(uu)), abs(w[k]) / np.linalg.norm(w))
print("one-hot cosine = |w_k|/|w| for any scale: ok")
