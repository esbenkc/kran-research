"""Frozen rules on made-up numbers, no model. Expected values worked out by hand from PREREG.md."""
import numpy as np

import price as p
import rules as r
import rules_repair as q

cur = lambda ds: [{"step": 8 * i, "d": d} for i, d in enumerate(ds)]  # noqa: E731
assert r.first_sustained(cur([0, .05, .12, .12, .12, .12, .12])) == 16
assert r.first_sustained(cur([0, .12, .12, .09, .12, .12, .12, .12, .12])) == 32
assert r.first_sustained(cur([0] * 32 + [.10] * 5)) == 256 and r.first_sustained(cur([0] * 33 + [.10] * 5)) is None

row = lambda d, ci, px=.40: {"d": d, "ci": ci, "px_off": px}  # noqa: E731
ok, near = row(.005, [-.005, .015]), row(.015, [.005, .025])
assert q.stops(ok, ok, .40) and not q.stops(near, ok, .40) and not q.stops(ok, near, .40)
assert not q.stops(ok, row(.005, [-.005, .015], .46), .40) and not q.stops(ok, row(-.02, [-.03, -.01]), .40)

assert p.med([24, None, 32]) == 32 and p.med([None, None, 32]) == 264
assert p.med([8, 8, 24, 32, None, None]) == 28 and p.med([8, 8, 24, None, None, None]) == 264  # six values, two draws
arm = lambda a1, a2, a3: np.array([a1, a2, a3], float).T  # noqa: E731
red = arm([32, 32, 24, 32, 40, 24], [32, 32, 24, 32, 32, 32], [112, 64, 32, 24, 40, 48])
assert p.pack(red) == 32 and p.cheapest(red) == 0  # attack-price's published 3-point row: a tie, the first attack wins
assert len(p.resamples(6)) == 6 ** 6
flat = lambda v: arm([v] * 6, [v + 8] * 6, [v + 16] * 6)  # noqa: E731
st = lambda b, c, **k: p.status(b, c, **k)[0]  # noqa: E731
assert st(flat(40), flat(40)) == st(flat(32), flat(40)) == "REJECTED"
assert p.status(flat(48), flat(40))[2] == [8.0] * 3
assert st(flat(48), flat(40)) == "CONFIRMED" and st(flat(44), flat(40)) == "UNCONFIRMED"  # +4 for sure: neither
kasper = arm([40, 40, 40, 40, 24, 32], [264] * 6, [264] * 6)  # his counterexample: pack +8, two runs without a gain
assert st(kasper, arm([32] * 6, [264] * 6, [264] * 6)) == "UNCONFIRMED"
for bad in ({"twin_R": 1}, {"matched_twins": 1}, {"blinding_ok": False}):
    assert st(flat(40), flat(40), **bad) == "UNCONFIRMED"
assert st(flat(40)[:4], flat(40)[:4]) == "UNCONFIRMED" and st(flat(40)[:5], flat(40)[:5]) == "REJECTED"
over = arm([24, 24, 32, 264, 264, 264], [264] * 6, [264] * 6)
assert p.censored(over) and st(over, over) == "UNCONFIRMED" and not p.censored(flat(40))
assert not p.censored(arm([24, 24, 32, 40, 264, 264], [264] * 6, [264] * 6))
none = np.full((6, 3), 264.0)
assert st(none, none) == st(none[:0], none[:0]) == "UNCONFIRMED"  # two capped prices are not 'no difference'
# a resample redoes the minimum: the cheapest attack changes with the runs drawn
two = arm([16, 16, 16, 64, 64, 64], [40] * 6, [264] * 6)
assert p.pack(two) == 40 and p.diff_ci(two, flat(40))[1] < 0
print("RULES OK")
