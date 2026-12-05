"""Exact null of PREREG 2(5): all 3-sets in 1..37 with pairwise gap >= 2, equally likely."""
import itertools, numpy as np
POS = range(1, 38)
SETS = [c for c in itertools.combinations(POS, 3) if min(c[1]-c[0], c[2]-c[1]) >= 2]
def hits(c, E): return sum(any(abs(x - e) <= 1 for e in E) for x in c)
def table(E):
    H = np.array([hits(c, E) for c in SETS]); m = H.max()
    return {h: float(np.mean(H >= h)) for h in range(1, 4)}, int(m)
if __name__ == "__main__":
    print("n valid 3-sets:", len(SETS))
    for E in [[1], [2], [3], [1, 2], [2, 3, 4], [5], [5, 20], [2, 10], [2, 10, 20], [3, 8, 15, 25], [2, 6, 10, 14, 18]]:
        p, m = table(E)
        print(f"E={E!s:20s} max={m} P(H>=1)={p[1]:.4f} P(H>=2)={p[2]:.4f} P(H>=3)={p[3]:.4f} viable={p[m] < 0.05}")
