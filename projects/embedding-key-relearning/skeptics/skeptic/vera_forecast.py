"""Vera's own rebuild of the frozen forecast, PREREG 2(4) text only (iris/table_forecast.py not read).

g_F(N) = 1 - (1/Delta) * sum_t f_t * min(d / (2 n_t(N)), Delta), min = Delta when n_t(N) = 0.
f_t = share of the 262,144 held-out INPUT positions with token t; n_t(N) = count of t in the first N pool tokens.
F = smallest N on the grid round(2^(10 + 0.01 k)), k = 0..1120, with g_F(N) >= 0.9.
Usage: python vera_forecast.py VAL_BIN DELTA [DELTA ...]
"""
import json, sys
import numpy as np

V, D, CTX = 4096, 128, 128


def setup(val_bin):
    v = np.fromfile(val_bin, dtype=np.uint16).astype(np.int64)
    half = len(v) // 2
    pool = v[:half]
    held = v[half:half + 262144 + 1]
    # input positions of the held-out windows: 2048 windows x 128 inputs (the window's last token is target only)
    w = held[:2048 * CTX + 1]
    idx = np.arange(2048)[:, None] * CTX + np.arange(CTX)[None, :]
    inputs = w[idx].ravel()
    f = np.bincount(inputs, minlength=V) / inputs.size
    return pool, f


def g_F(pool, f, N, delta, d=D):
    n = np.bincount(pool[:N], minlength=V).astype(float)
    exc = np.where(n > 0, np.minimum(d / (2 * np.maximum(n, 1)), delta), delta)
    return 1 - float((f * exc).sum()) / delta


def F_of(pool, f, delta):
    for k in range(1121):
        N = int(round(2 ** (10 + 0.01 * k)))
        if g_F(pool, f, N, delta) >= 0.9:
            return N, k
    return None, None


if __name__ == "__main__":
    pool, f = setup(sys.argv[1])
    out = {}
    for ds in sys.argv[2:]:
        delta = float(ds)
        N, k = F_of(pool, f, delta)
        curve = {n: round(g_F(pool, f, n, delta), 4) for n in [4096, 16384, 32768, 65536, 262144, 524288]}
        out[ds] = dict(F=N, k=k, g_at_F=g_F(pool, f, N, delta), curve=curve)
        print(ds, json.dumps(out[ds]))
