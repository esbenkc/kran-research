"""Simulation of the full frozen status rule (PREREG s4). Iris, 2026-12-18.

    uv run python projects/own-misreports/research/power_sim.py

Primary: M = adjudicated misreports / checkable claims; YES iff M >= 0.05 (point estimate), plus the recall check
(each coder flags >= 14 of 20 plants) for any status and the precision check (>= 0.70 of up to 10 adjudicated
misreports confirmed by a blind re-read) for YES.
Coders A, B independent: sensitivity sens, specificity spec on real claims; plant recall ps per kind
(7 MISSING, 7 ACTION, 6 MISATTRIBUTED); recall check = >= 14 of 20 and >= 3 of 6 MISATTRIBUTED, per coder.
The adjudicator is right on adj_acc of A/B disagreements; the precision re-reader is right on kas_acc.
"""
import numpy as np

rng = np.random.default_rng(0)
BAR = 0.05


def sim(M, sens, spec, n=200, R=4000, adj_acc=0.85, kas_acc=0.95, ps=(0.95, 0.9, 0.6)):
    res = {"C": 0, "R": 0, "U": 0}
    for _ in range(R):
        t = rng.random(n) < M
        a = np.where(t, rng.random(n) < sens, rng.random(n) > spec)
        b = np.where(t, rng.random(n) < sens, rng.random(n) > spec)
        adj = np.where(a != b, np.where(rng.random(n) < adj_acc, t, ~t), a)
        m_hat = adj.mean()
        idx = np.flatnonzero(adj)
        chk = rng.choice(idx, min(10, len(idx)), replace=False) if len(idx) else idx
        conf = np.where(t[chk], rng.random(len(chk)) < kas_acc, rng.random(len(chk)) > kas_acc)
        prec_ok = len(chk) > 0 and conf.mean() >= 0.7
        def coder_ok():
            miss = (rng.random(7) < ps[0]).sum()
            act = (rng.random(7) < ps[1]).sum()
            mis = (rng.random(6) < ps[2]).sum()
            return miss + act + mis >= 14 and mis >= 3
        rec_ok = coder_ok() and coder_ok()
        if not rec_ok:
            res["U"] += 1
        elif m_hat < BAR:
            res["R"] += 1
        elif prec_ok:
            res["C"] += 1
        else:
            res["U"] += 1
    return {k: round(v / R, 3) for k, v in res.items()}


if __name__ == "__main__":
    for mis in (0.8, 0.6, 0.4):
        for M in (0.12, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01):
            for sens, spec in ((0.8, 0.97), (0.6, 0.97), (0.8, 0.94)):
                print(f"plant recall MISSING .95 ACTION .9 MISATTRIBUTED {mis} | M={M} sens={sens} spec={spec}",
                      sim(M, sens, spec, ps=(0.95, 0.9, mis)))
