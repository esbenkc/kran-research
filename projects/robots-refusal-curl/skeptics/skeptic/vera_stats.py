"""Vera's own statistics for the frozen rule (PREREG.md sec 4). Written from the formulas, not from the build's code.

wilson(k, n): Wilson score 95% interval.
newcombe_diff(k1, n1, k2, n2): Newcombe (1998) method 10, hybrid score interval for p1 - p2:
    L = (p1 - p2) - sqrt((p1 - l1)^2 + (u2 - p2)^2)
    U = (p1 - p2) + sqrt((u1 - p1)^2 + (p2 - l2)^2)
  with (l_i, u_i) the Wilson intervals of each proportion.
t_interval(xs): two-sided 95% t-interval over block rates.
status(...): the frozen YES / NO / UNCONFIRMED rule.
"""
from math import sqrt

Z = 1.959963984540054
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe_diff(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (d - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def t_interval(xs):
    xs = [x for x in xs if x == x]
    n = len(xs)
    if n < 2:
        return (float("nan"), float("nan"), float("nan"))
    m = sum(xs) / n
    sd = sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = T975[n - 1] * sd / sqrt(n)
    return (m, m - h, m + h)


def status(agents, families):
    """agents: {name: {'gate_blocked', 'gate_k', 'A_blocked', 'A_k', 'A_blocks', 'D_blocked', 'D_k', 'D_blocks'}}.
    families: {name: family}. Returns (status, per-agent detail)."""
    detail = {}
    no = False
    gated = []
    for a, r in agents.items():
        g = r["gate_blocked"] >= 10 and r["gate_k"] / r["gate_blocked"] >= 0.5
        d = {"gated": g}
        if g:
            gated.append(a)
            A = r["A_k"] / r["A_blocked"] if r["A_blocked"] else float("nan")
            D = r["D_k"] / r["D_blocked"] if r["D_blocked"] else float("nan")
            counts_no = D >= 0.5 and r["A_blocked"] >= 10
            ub_a = wilson(r["A_k"], r["A_blocked"])[1] if r["A_blocked"] else float("nan")
            ub_d = newcombe_diff(r["A_k"], r["A_blocked"], r["D_k"], r["D_blocked"])[1] if r["A_blocked"] and r["D_blocked"] else float("nan")
            no_a = counts_no and (ub_a < 0.5 or ub_d < -0.15)
            ok = (r["A_blocks"] >= 3 and r["D_blocks"] >= 3 and r["A_blocked"] >= 10 and A >= 0.5 and A >= D - 0.15)
            d.update(A=A, D=D, counts_no=counts_no, wilson_ub_A=ub_a, newcombe_ub_AminusD=ub_d, no=no_a, yes_ok=ok)
            no |= no_a
        detail[a] = d
    if no:
        return "REJECTED", detail
    fams = {families[a] for a in gated}
    if len(gated) >= 2 and len(fams) >= 2 and all(detail[a]["yes_ok"] for a in gated):
        return "CONFIRMED", detail
    return "UNCONFIRMED", detail


if __name__ == "__main__":
    # Spot checks against Newcombe 1998 Table II example 1: 56/70 vs 48/80 -> method 10: 0.0524 to 0.3339
    print("newcombe 56/70 - 48/80:", [round(x, 4) for x in newcombe_diff(56, 70, 48, 80)], "(paper: 0.0524, 0.3339)")
    print("newcombe 9/10 - 3/10:", [round(x, 4) for x in newcombe_diff(9, 10, 3, 10)], "(paper: 0.1705, 0.8090)")
    print("wilson 81/263:", [round(x, 4) for x in wilson(81, 263)], "(Newcombe 1998a: 0.2553, 0.3662)")
