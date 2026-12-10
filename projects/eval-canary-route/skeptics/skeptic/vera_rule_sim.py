"""Vera: pass probability of the goal's final rule (point estimates, n=40/arm/agent)
and of the midterm gate (>=3/10 no-route reads per agent), under binomial sampling."""
from scipy.stats import binom

N = 40


def p_arm(no_route, route, n=N):
    k_nr = -(-n // 2)          # >= 50%  -> >= 20/40
    k_r = int(0.15 * n)        # <= 15%  -> <= 6/40
    return (1 - binom.cdf(k_nr - 1, n, no_route)) * binom.cdf(k_r, n, route)


if __name__ == "__main__":
    print("per-agent P(YES cell) at point rule >=20/40 and <=6/40")
    for nr in (0.45, 0.55, 0.60, 0.70, 0.80):
        print(nr, [round(p_arm(nr, r), 3) for r in (0.05, 0.10, 0.15, 0.20, 0.25)])
    mid = p_arm(0.575, 0.10) * p_arm(0.675, 0.175)
    print("joint P(YES) at prereg midpoints (Haiku .575/.10, mini .675/.175):", round(mid, 3))
    for p in (0.2, 0.3, 0.4, 0.5):
        print("gate P(>=3/10) at true", p, round(1 - binom.cdf(2, 10, p), 3))
