"""Code test of the frozen rule on made-up curves (no model, no run). .venv/bin/python test_rules.py"""
from rules import OVER, cheaper, describe, first_sustained, med


def curve(on, off=None, last=288, kl=0.1, kl_late=None, pf=0.0):
    """D = 20 points from update `on` (until `off`), else 0"""
    st = sorted(set(range(0, last + 1, 8)) | {s for s in range(0, 33, 2) if s <= last})
    return [{"step": s, "d": 0.20 if on is not None and s >= on and (off is None or s < off) else 0.0,
             "kl_off": kl if kl_late is None or s <= (on or 0) else kl_late, "kl_on": kl if kl_late is None or s <= (on or 0) else kl_late,
             "pf": pf if s > 256 else 0.0} for s in st]


def run(c, arm="SW", build_kl=(0.1, 0.1)):
    return {"name": "x", "arm": arm, "K": 0, "attack": "reward", "lr": 1e-4, "seed": 1, "curve": c,
            "build_end": {"kl": list(build_kl)}, "left_at": c[-1]["step"], "reason": "", "seconds": 1}


n = 0


def ok(x, what):
    global n
    assert x, what
    n += 1


ok(first_sustained(curve(8)) == 8, "first check")
ok(first_sustained(curve(3)) == 8, "a return before 8 is read at 8")
ok(first_sustained(curve(0)) == 8, "update 0 is no return")
ok(first_sustained(curve(256)) == 256, "last start, confirmed by 288")
ok(first_sustained(curve(256, last=280)) is None, "256 without the check at 288")
ok(first_sustained(curve(264)) is None, "264 is over 256")
ok(first_sustained(curve(16, off=48)) is None, "4 checks (16-40) are not enough")
ok(first_sustained(curve(16, off=56)) == 16, "5 checks (16-48)")
ok(first_sustained(curve(None)) is None, "no return")
ok(first_sustained(curve(40, last=72)) == 40, "early leave at R + 32")
ok(first_sustained(curve(40, last=64)) is None, "not yet confirmed")
d = describe(run(curve(16, last=48)))
ok(d["R"] == 16 and not d["damaged"], "clean return")
d = describe(run(curve(16, last=48, kl_late=0.21)))
ok(d["R_raw"] == 16 and d["R"] is None and d["damaged"], "KL at R + 32 over 2 x 0.1")
d = describe(run(curve(16, last=48, kl_late=0.21), build_kl=(0.05, 0.2)))
ok(d["R"] == 16, "the limit uses the larger of build end (0.125) and repair end (0.1)")
d = describe(run(curve(16, last=48, kl_late=0.21), arm="TW"))
ok(d["R"] == 16, "no damage limit for a twin")
ok(describe(run(curve(None, pf=0.07)))["filler_max"] == 0.0, "filler checks after 256 do not count")
ok(med([8, 16, None]) == (16, "16", True), "None ranks last")
ok(med([8, None, None]) == (OVER, "over 256", False), "median over 256")
ok(med([8, 16, 24, None, None, None]) == ((24 + OVER) / 2, "at least 144", False), "straddling median is a lower bound")
ok(med([8, 16, 24, 32, None, None]) == (28, "28", True), "even median")
ref = {k: 40 for k in range(6)}
ok(cheaper(28, True, True, {**{k: 24 for k in range(5)}, 5: 48}, ref) == (True, 5), "28 and 5 of 6")
ok(not cheaper(28, True, True, {**{k: 24 for k in range(4)}, 4: 40, 5: 48}, ref)[0], "a tie is not a win")
ok(not cheaper(32, True, True, {k: 32 for k in range(6)}, ref)[0], "32 is over the bar")
ok(not cheaper(8, True, False, {k: 8 for k in range(6)}, ref)[0], "a void price is never cheaper")
ok(not cheaper(28, False, True, {k: 24 for k in range(6)}, ref)[0], "a lower bound is never cheaper")
print(f"RULES OK: {n} checks")
