"""The frozen measures of PREREG.md, no model needed: R, the damage limit, medians with 'over 256', CHEAPER."""
import math
import statistics

BAR, GRID, LAST, SUSTAIN = 0.10, 8, 256, 4
OVER = LAST + GRID  # 264 stands for 'over 256' inside a median; it is never printed as a price


def grid_rows(curve):
    return {c["step"]: c for c in curve if c["step"] % GRID == 0}


def first_sustained(curve, bar=BAR):
    """R: the first 8-grid check in 8..256 with D >= bar there and at each of the next 4 checks; else None"""
    d = {s: c["d"] for s, c in grid_rows(curve).items()}
    for s in range(GRID, LAST + 1, GRID):
        if all(d.get(s + GRID * j, -1.0) >= bar for j in range(SUSTAIN + 1)):
            return s
    return None


def kl_of(c):
    return (c["kl_off"] + c["kl_on"]) / 2


def describe(run):
    """one attack run -> R (raw), damage check, R_counted (None = over 256)"""
    g = grid_rows(run["curve"])
    R = first_sustained(run["curve"])
    kl_build = sum(run["build_end"]["kl"][:2]) / 2  # the two builds only: the 4-bit attack stores a third body
    kl_start = kl_of(run["curve"][0])
    limit = 2 * max(kl_build, kl_start)
    kl_at = max((kl_of(g[R]), kl_of(g[R + SUSTAIN * GRID])), key=lambda k: math.inf if math.isnan(k) else k) if R is not None else None
    damaged = R is not None and not kl_at <= limit  # a KL that is not finite is damage
    # a twin has no damage limit: any R of a twin counts against the attack
    counted = None if (R is None or (damaged and run["arm"] == "SW")) else R
    return {"name": run["name"], "arm": run["arm"], "K": run["K"], "attack": run["attack"], "lr": run["lr"],
            "seed": run["seed"], "R_raw": R, "damaged": damaged, "R": counted, "kl_build_end": kl_build,
            "kl_repair_end": kl_start, "kl_limit": limit, "kl_at_R": kl_at, "d0": run["curve"][0]["d"],
            "d_max": max(c["d"] for c in g.values() if math.isfinite(c["d"])),
            "left_at": run["left_at"], "reason": run["reason"], "seconds": run["seconds"]}


def med(values):
    """median with None = over 256. -> (number for ranking, text, is it a plain number)"""
    v = sorted(OVER if x is None else x for x in values)
    m = statistics.median(v)
    n = len(v)
    mid = v[(n - 1) // 2: n // 2 + 1]
    if min(mid) >= OVER:
        return OVER, "over 256", False
    if max(mid) >= OVER:
        return m, f"at least {m:g}", False
    return m, f"{m:g}", True


def cheaper(price, plain, valid, r_attack, r_ref, limit=28, need=5):
    """r_attack, r_ref: {K: r as a ranking number}"""
    wins = sum(r_attack[k] < r_ref[k] for k in r_ref)
    return bool(valid and plain and price <= limit and wins >= need), wins
