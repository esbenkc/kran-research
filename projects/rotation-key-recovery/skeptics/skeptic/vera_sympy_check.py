"""Vera: sympy check of the counting-law algebra (derivation.md step 3)."""
import sympy as sp

d, N, Delta = sp.symbols("d N Delta", positive=True)
p = d * (d - 1) / 2
excess = p / (2 * N)
g = 1 - excess / Delta
Nstar = sp.solve(sp.Eq(g, sp.Rational(9, 10)), N)[0]
assert sp.simplify(Nstar - 5 * p / Delta) == 0
assert sp.simplify(Nstar - sp.Rational(5, 2) * d * (d - 1) / Delta) == 0
print("N* =", sp.simplify(Nstar))
for dd in (64, 128, 256, 512):
    v = Nstar.subs({d: dd, Delta: 3})
    print(dd, int(v), "tokens =", round(float(v) / dd, 1), "* d")
