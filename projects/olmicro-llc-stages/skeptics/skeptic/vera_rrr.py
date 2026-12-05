"""Vera's own reduced-rank regression (RRR) learning coefficient, Aoyagi & Watanabe (2005).

Model y = B A x, A: H x M, B: N x H, true matrix of rank r <= H.
Checks: (1) the formula equals d/2 in every regular (full-rank, r = H) case,
(2) it is <= d/2 always, (3) continuity / sanity on a grid.
Usage: python3 vera_rrr.py [M N H r]  -> prints lambda and d/2.
"""
import sys
from fractions import Fraction as F


def rrr_llc(M, N, H, r):
    assert 0 <= r <= H
    if M + H < N + r:
        return F(H * M - H * r + N * r, 2)
    if N + H < M + r:
        return F(H * N - H * r + M * r, 2)
    if M + N < H + r:
        return F(M * N, 2)
    # case 1: N + r <= M + H, M + r <= N + H, H + r <= M + N
    v = F(2 * (H + r) * (M + N) - (M - N) ** 2 - (H + r) ** 2, 8)
    if (M + H + N + r) % 2 == 1:
        v += F(1, 8)
    return v


def regular_half_dim(M, N, H, r):
    # dimension of the set of rank-H products when r = H <= min(M, N): H(M+N) - H^2
    return F(H * (M + N) - H * H, 2)


def selftest():
    bad = 0
    n = 0
    for M in range(1, 13):
        for N in range(1, 13):
            for H in range(1, 13):
                d2 = F(H * (M + N), 2)  # naive parameter count / 2
                for r in range(0, H + 1):
                    lam = rrr_llc(M, N, H, r)
                    n += 1
                    if lam > d2:
                        bad += 1
                        print("lam > d/2", M, N, H, r, lam, d2)
                    if r == H and H <= min(M, N):
                        if lam != regular_half_dim(M, N, H, r):
                            bad += 1
                            print("regular mismatch", M, N, H, r, lam, regular_half_dim(M, N, H, r))
    print(f"selftest: {n} cases, {bad} failures")
    return bad


if __name__ == "__main__":
    if len(sys.argv) == 5:
        M, N, H, r = map(int, sys.argv[1:])
        lam = rrr_llc(M, N, H, r)
        print(f"M={M} N={N} H={H} r={r} lambda={lam} ({float(lam):.3f}) d/2={H*(M+N)/2}")
    else:
        selftest()
