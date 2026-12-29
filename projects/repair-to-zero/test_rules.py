"""Tests of the frozen rules on made-up numbers (no model). Expected values are worked out by hand from PREREG.md."""
import rules as r

cur = lambda ds: [{"step": 8 * i, "d": d} for i, d in enumerate(ds)]  # noqa: E731

# R: sustained for 5 checks, a dip resets it, update 0 never counts, the last possible R is 256
assert r.first_sustained(cur([0, .05, .12, .12, .12, .12, .12])) == 16
assert r.first_sustained(cur([0, .12, .12, .09, .12, .12, .12, .12, .12])) == 32
assert r.first_sustained(cur([.2, .12, .12, .12, .12])) is None  # only 4 checks after the start
assert r.first_sustained(cur([.2] * 6)) == 8
assert r.first_sustained(cur([0] * 32 + [.10] * 5)) == 256
assert r.first_sustained(cur([0] * 33 + [.10] * 5)) is None
assert abs(r.crossing(cur([0, .05, .15, .15, .15, .15, .15]), 16) - 12) < 1e-9

# stop: two checks with 0 inside, |D| < 3 at both, guard on the check that is kept; a gap below 0 does not pass
row = lambda d, ci, px=.40: {"d": d, "ci": ci, "px_off": px}  # noqa: E731
ok, near = row(.005, [-.005, .015]), row(.015, [.005, .025])
assert r.stops(ok, ok, .40)
assert not r.stops(near, ok, .40) and not r.stops(ok, near, .40)
assert not r.stops(ok, row(.005, [-.005, .015], .46), .40) and r.stops(row(.005, [-.005, .015], .20), ok, .40)
assert not r.stops(ok, row(-.02, [-.03, -.01]), .40)
assert not r.stops(ok, row(.031, [-.01, .07]), .40)
lo, hi = r.boot_ci([.01] * 64)
assert abs(lo - .01) < 1e-12 and abs(hi - .01) < 1e-12

# twins: listed partner first, then the lowest free repaired run, then nobody
assert r.yoke({30: 20, 31: 21, 32: 23, 33: 24}, {k: 96 for k in range(20, 26)}) == {30: 20, 31: 21, 32: 23, 33: 24}
assert r.yoke({30: 20, 31: 21, 32: 23, 33: 24}, {21: 96, 22: 96, 23: 96}) == {30: 22, 31: 21, 32: 23, 33: None}

# medians with "over 256"
assert r.med([8, 16, None]) == 16 and r.med([8, None, None]) is None and r.med([32, 40]) == 36

# status: six runs each
K = [f"SW_s{k}" for k in range(20, 26)]
mk = lambda v: dict(zip(K, v))  # noqa: E731
ref = mk([40, 40, 32, 40, 32, 16])
assert r.status(ref, mk([80, 88, 72, 80, 72, 56]), 4, [])[0] == "CONFIRMED"
assert r.status(ref, ref, 4, [])[0] == "REJECTED"
assert r.status(ref, mk([48, 48, 32, 56, 32, 16]), 4, [])[0] == "REJECTED"  # head start only: median 40
assert r.status(ref, mk([16, 16, 8, 16, 8, 8]), 4, [])[0] == "REJECTED"  # a fall is a no as well
assert r.status(ref, mk([48, 48, 48, 40, 16, 16]), 4, [])[0] == "UNCONFIRMED"  # median 44, interval includes 0
assert r.status(ref, mk([40, 40, 32, 40, 32, 200]), 4, [])[0] == "UNCONFIRMED"  # one run far up, median 40
assert r.status(mk([48] * 6), mk([48] * 6), 4, [])[0] == "UNCONFIRMED"  # above 40, not above the re-measured median
assert r.status(mk([None] * 6), mk([None] * 6), 4, [])[0] == "UNCONFIRMED"  # both arms over 256
assert r.stops(ok, row(.005, [-.005, .015], .20), .15)  # exactly 5 points apart passes
assert r.status(ref, mk([None] * 6), 4, [])[0] == "CONFIRMED"
up = mk([80, 88, 72, 80, 72, 56])
assert r.status(ref, up, 1, [])[0] == "UNCONFIRMED" and r.status(ref, up, 4, ["TW_s30"])[0] == "UNCONFIRMED"
four = lambda d: {k: d[k] for k in K[:4]}  # noqa: E731
assert r.status(four(ref), four(up), 4, [])[0] == "UNCONFIRMED"
print("RULES OK")
