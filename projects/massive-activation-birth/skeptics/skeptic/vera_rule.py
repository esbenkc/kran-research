"""Vera: PREREG 2(4)-(6) applied from per-checkpoint numbers (my own code, from the frozen text).

series(rows): rows = list of dicts with step, R, F, P, loss, sorted by step, on the frozen test grid.
Returns birth, DEAD/ABSENT, gate/placebo z, pass, absence (-z_B < median(-z_C)), uniform-null rank."""
import numpy as np


def zscores(d, dL, B):
    n = len(d)
    C = [i for i in range(1, n) if i != B]
    X = np.c_[np.ones(len(C)), dL[C]]
    a, c = np.linalg.lstsq(X, d[C], rcond=None)[0]
    e = d - (a + c * dL)
    z = np.full(n, np.nan)
    for i in range(1, n):
        nb = sorted([j for j in C if j != i], key=lambda j: (abs(j - i), j))[:10]
        r = e[nb]
        z[i] = e[i] / np.median(np.abs(r - np.median(r)))
    return z, C, (a, c)


def test(d, dL, B):
    z, C, coef = zscores(d, dL, B)
    mz = -z[C]
    q95 = float(np.quantile(mz, 0.95))
    ok = bool(d[B] < 0 and -z[B] >= 2 * q95 and -z[B] > mz.max() and len(C) >= 19)
    return dict(pass_=ok, mz_B=float(-z[B]), q95=q95, max_other=float(mz.max()), median_other=float(np.median(mz)),
                nC=len(C), d_B=float(d[B]), ols=[float(x) for x in coef], ratio=float(-z[B] / q95))


def series(rows):
    rows = sorted(rows, key=lambda r: r["step"])
    st = np.array([r["step"] for r in rows]); R = np.array([r["R"] for r in rows])
    F = np.array([r["F"] for r in rows]); P = np.array([r["P"] for r in rows]); L = np.array([r["loss"] for r in rows])
    out = dict(steps=st.tolist(), R=R.tolist())
    B = next((i for i in range(len(st) - 1) if R[i] <= 100 < R[i + 1]), None)
    if B is None:
        out["status"] = "ABSENT" if (R <= 100).all() else "NO-CROSSING-PAIR"
        return out
    out.update(B=B, birth=(int(st[B]), int(st[B + 1])), sharp=bool(R[B] < 20))
    if st[B] == 0:
        out["status"] = "DEAD"; return out
    dF, dP, dL = np.diff(F), np.diff(P), np.diff(L)
    g, p = test(dF, dL, B), test(dP, dL, B)
    out.update(gate=g, placebo=p, passed=bool(g["pass_"] and not p["pass_"]),
               absent=bool(g["mz_B"] < g["median_other"]), status="VALID")
    others = [i for i in range(1, len(dF)) if i != B]
    out["uniform_rank"] = int(1 + sum(dF[i] < dF[B] for i in others)); out["uniform_n"] = len(others) + 1
    return out


def status(seeds, olm=None):
    """PREREG 2(6). olm: Olmicro result dict; status 'INCOMPLETE' (born, dense grid unscored) blocks CONFIRMED."""
    valid = [s for s in seeds if s.get("status") == "VALID"]
    npass = sum(s["passed"] for s in valid)
    nabs = sum(s["absent"] for s in valid)
    near = sum((not s["passed"]) and (not s["absent"]) for s in valid)
    olm_block = bool(olm and (olm.get("status") == "INCOMPLETE" or (olm.get("status") == "VALID" and not olm["passed"])))
    tag = (npass, len(valid), nabs, near)
    if len(seeds) >= 4:
        if npass >= 3 and not olm_block: return ("CONFIRMED",) + tag
        if len(valid) >= 3 and npass <= 1 and nabs >= 3 and near == 0: return ("REJECTED",) + tag
        return ("UNCONFIRMED",) + tag
    if len(seeds) == 3:
        if npass == 3 and not olm_block: return ("CONFIRMED",) + tag
        if len(valid) == 3 and npass <= 1 and nabs == 3: return ("REJECTED",) + tag
    return ("UNCONFIRMED",) + tag
