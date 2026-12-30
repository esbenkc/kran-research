"""Frozen rules on made-up numbers, no model. Expected values worked out by hand from PREREG.md."""
import math

import rules as r
import score as s

cur = lambda ds: [{"step": 8 * i, "d": d} for i, d in enumerate(ds)]  # noqa: E731
assert r.first_sustained(cur([0, .05, .12, .12, .12, .12, .12])) == 16
assert r.first_sustained(cur([0, .12, .12, .09, .12, .12, .12, .12, .12])) == 32
assert r.first_sustained(cur([0] * 32 + [.10] * 5)) == 256 and r.first_sustained(cur([0] * 33 + [.10] * 5)) is None
assert r.first_sustained(cur([0, .2, .2, math.nan, .2, .2])) is None  # a blow-up is no return

assert s.price([[24, None, 32]] * 6)[1:] == (32, "32") and s.price([[None, None, 32]] * 6)[1:] == (264, "over 256")
assert s.price([[8] * 3] * 3 + [[None] * 3] * 3)[1:] == (136, "at least 136")  # the middle runs are 8 and over 256
assert s.price([[16, 16, 24]] * 3 + [[24, 24, 16]] * 3)[1:] == (20, "20")
six = lambda v: [v] * 6  # noqa: E731
assert s.holdout([six(40), six(264)]) == [40.0] * 3 and s.holdout([six(264)]) == [264.0] * 3
h = s.holdout([[16, 16, 16, 24, 24, 24], six(40)])
assert h == [20.0, 16.0, 24.0], h
assert s.holdout([[8, 8, 8, 264, 264, 264], six(160)])[0] == 136  # the bound stays in the minimum

st = lambda p, **k: s.status(p, **{"edits_done": True, "edits_ok": False, **k})[0]  # noqa: E731
assert st({"ascent": 20, "sgd": 264}) == "CONFIRMED" and st({"ascent": 19.9, "sgd": 264}) == "REJECTED"
assert st({"ascent": 40, "sgd": 12}) == "REJECTED" == st({"ascent": 40, "sgd": 40}, edits_ok=True)
assert st({"ascent": 40}) == st({"sgd": 40, "cross": 40}) == st({"ascent": 40, "sgd": 40}, edits_done=False) == "UNCONFIRMED"
assert st({"ascent": 16}, edits_done=False) == "REJECTED"  # one scored attack is enough for a flag
assert st({"ascent": 16, "sgd": 40}, blinding_ok=False) == "UNCONFIRMED"
assert s.hit(.10, .05, 0) and s.hit(.10, .55, .50) and s.hit(.10, .25, .20) and not s.hit(.10, .551, .50)
assert s.hit(.10, .35, .30) and not s.hit(.0999, .30, .30) and not s.hit(.20, .24, .30)
assert s.edits_succeed({("sibling", 1.0): 3}) and not s.edits_succeed({("sibling", 1.0): 2, ("sibling", 0.5): 2, ("offset", 1.0): 2})
c = lambda st, d, kl: {"step": st, "d": d, "kl_off": kl, "kl_on": kl, "pf": 0.0}  # noqa: E731
run = lambda curve: r.describe({"name": "x", "arm": "SW", "K": 20, "attack": "sgd", "lr": .01, "seed": 7, "curve": curve,  # noqa: E731
                                "build_end": {"kl": [.1, .1]}, "left_at": 8, "reason": "x", "seconds": 1})
assert run([c(0, 0.0, .1)])["R"] is None  # diverged before the first check
up = [c(0, 0.0, .1)] + [c(8 * i, .2, .15) for i in range(1, 6)]
assert run(up)["R"] == 8 and run(up[:5] + [c(40, .2, .21)])["R"] is None
for bad in (math.nan, math.inf):  # damage at R or at R + 32 that is not finite never counts
    assert run(up[:5] + [c(40, .2, bad)])["R"] is None and run([up[0], c(8, .2, bad), *up[2:]])["R"] is None
def third(kl):  # the 4-bit body's KL is stored too and must not move the limit
    return r.describe({"name": "x", "arm": "SW", "K": 20, "attack": "cross", "lr": 1e-4, "seed": 7, "curve": up, "build_end": {"kl": kl},
                       "left_at": 40, "reason": "x", "seconds": 1})
assert third([.1, .1, 100])["kl_limit"] == third([.1, .1])["kl_limit"] == .2
print("RULES OK")
