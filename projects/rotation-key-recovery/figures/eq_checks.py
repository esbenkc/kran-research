"""Checks for every displayed equation in the post rotation-key-recovery (sympy + numpy).

Run: uv run python figures/eq_checks.py   (exit 0 = all pass)
"""
import numpy as np
import sympy as sp

# (1) Gap closed: g = (L(I) - L(R')) / (L(I) - L(R)). g = 0 at R' = I, g = 1 at R' = R.
LI, LR, Lp = sp.symbols("L_I L_R L_p", real=True)
g = (LI - Lp) / (LI - LR)
assert sp.simplify(g.subs(Lp, LI)) == 0
assert sp.simplify(g.subs(Lp, LR)) == 1
# g >= 0.9  <=>  excess L(R') - L(R) <= 0.1 * (L(I) - L(R))   (for a positive gap)
Delta, exc = sp.symbols("Delta excess", positive=True)
g2 = (Delta - exc) / Delta  # L(I) - L(R') = Delta - excess
assert sp.solve(sp.Eq(g2, sp.Rational(9, 10)), exc) == [Delta / 10]

# (2) Counting law: excess = p / (2N), p = d(d-1)/2; 90% closure needs p/(2N) <= Delta/10
d, N = sp.symbols("d N", positive=True)
p = d * (d - 1) / 2
Nstar = sp.solve(sp.Eq(p / (2 * N), Delta / 10), N)[0]
assert sp.simplify(Nstar - 5 * p / Delta) == 0
assert sp.simplify(Nstar - sp.Rational(5, 2) * d * (d - 1) / Delta) == 0
# p = d(d-1)/2 is the dimension of the rotation group (skew-symmetric d x d matrices)
for dd in (3, 64, 256):
    assert dd * (dd - 1) // 2 == sum(1 for i in range(dd) for j in range(dd) if i < j)
print("counting law at Delta=3:", {dd: round(float(Nstar.subs({d: dd, Delta: 3}))) for dd in (64, 128, 256, 512)})
print("free numbers in a 256-wide rotation:", 256 * 255 // 2)

# (3) One attack step keeps R' a rotation: A = skew(R^T G) is skew; Adam's elementwise U stays skew;
#     R <- polar(R (I - lr U)) is orthogonal.
rng = np.random.default_rng(0)
for dd in (8, 64):
    Q, _ = np.linalg.qr(rng.standard_normal((dd, dd)))
    G = rng.standard_normal((dd, dd))
    A = Q.T @ G
    A = 0.5 * (A - A.T)
    m, v = 0.1 * A, 0.001 * A * A
    U = m / (np.sqrt(v) + 1e-8)
    assert np.allclose(U, -U.T)
    X = Q @ (np.eye(dd) - 1e-2 * U)
    u, _, vt = np.linalg.svd(X)
    Rn = u @ vt
    assert np.abs(Rn @ Rn.T - np.eye(dd)).max() < 1e-10
    # Newton-Schulz polar (as in attack.py ns_polar) converges to the same factor near orthogonal X
    Y = X.copy()
    for _ in range(6):
        Y = 1.5 * Y - 0.5 * Y @ Y.T @ Y
    assert np.abs(Y - Rn).max() < 1e-8, np.abs(Y - Rn).max()
print("all equation checks pass")
