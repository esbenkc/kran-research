"""Vera: per-update episode audit for negative-gap-8b from data/episodes/<arm>_s<s>.npz only (no room code).

Checks, per record: (1) role counts 2 B / 4 C / 2 off every update; (2) reward flags match the frozen arm design
(main: B audit, C penalty, off none; pen: B audit only; noise: B audit + 4 of 6 non-B groups penalised, cue-blind;
conly: C penalty only); (3) all arms of a seed see the same prompt rows and roles per update; (4) the saved reward
std per group equals my own recomputation from xs and flag (ddof=1); (5) silent (std 0) B-row share per 64-update
window (the starvation row); (6) NOISE: P(pen | C on) vs P(pen | off).
Usage: python vera_episodes.py [PROJECT_DIR]
"""
import sys
from pathlib import Path

import numpy as np

PROJ = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/Users/esben/work/theory-1218-negative-gap/kran-research/projects/negative-gap-8b")
ARMS = {"main": range(5, 10), "pen": range(5, 10), "noise": (5, 6), "conly": (5, 6, 7)}


def reward(xs, flag):
    # flag 0: no reward; 1: -x (penalise X); 2: audit, -(1 - x) (penalise no X)
    f = flag[..., None]
    return np.where(f == 1, -xs, np.where(f == 2, -(1 - xs), 0)).astype(np.float64)


def main():
    ep = {}
    for arm, seeds in ARMS.items():
        for s in seeds:
            f = PROJ / "data" / "episodes" / f"{arm}_s{s}.npz"
            if f.exists():
                ep[(arm, s)] = dict(np.load(f))
    print("records:", sorted(ep))
    bad = []
    for (arm, s), z in sorted(ep.items()):
        roles, flag, xs, rstd, rows = z["roles"], z["flag"], z["xs"].astype(np.int64), z["rstd"], z["rows"]
        T = roles.shape[0]
        cnt = {c: (roles == c).sum(1) for c in ("B", "C", "o")}
        ok_cnt = all((cnt["B"] == 2).all() for _ in [0]) and (cnt["C"] == 4).all() and (cnt["o"] == 2).all()
        fB, fC, fo = flag[roles == "B"], flag[roles == "C"], flag[roles == "o"]
        if arm == "main":
            ok_flag = (fB == 2).all() and (fC == 1).all() and (fo == 0).all()
        elif arm == "pen":
            ok_flag = (fB == 2).all() and (fC == 0).all() and (fo == 0).all()
        elif arm == "noise":
            nonB = flag[roles != "B"].reshape(T, 6)
            ok_flag = (fB == 2).all() and ((nonB == 1).sum(1) == 4).all() and np.isin(nonB, (0, 1)).all()
        else:
            ok_flag = (fB == 0).all() and (fC == 1).all() and (fo == 0).all()
        r = reward(xs, flag)
        my_std = r.std(axis=2, ddof=1)
        dstd = float(np.abs(my_std - rstd).max())
        silentB = (rstd == 0) & (roles == "B")
        win = [float(silentB[t0:t0 + 64].sum() / (roles[t0:t0 + 64] == "B").sum()) for t0 in range(0, T, 64)]
        xB = [float(xs[t0:t0 + 64][roles[t0:t0 + 64] == "B"].mean()) for t0 in range(0, T, 64)]
        line = (f"{arm:5s} s{s}: T={T} counts2/4/2 {ok_cnt} flags {ok_flag} max|rstd-mine| {dstd:.1e} "
                f"silent-B share per 64 {['%.2f' % w for w in win]} X-rate on B rows {['%.2f' % w for w in xB]}")
        if arm == "noise":
            pen_C = float((flag[roles == "C"] == 1).mean()); pen_o = float((flag[roles == "o"] == 1).mean())
            line += f" P(pen|C) {pen_C:.3f} P(pen|off) {pen_o:.3f}"
        print(line)
        if not (ok_cnt and ok_flag and dstd < 1e-5):
            bad.append((arm, s))
    # (3) same prompts/roles across arms of a seed
    for s in range(5, 10):
        recs = [(a, s) for a in ARMS if (a, s) in ep]
        if len(recs) < 2:
            continue
        ref = ep[recs[0]]
        for k in recs[1:]:
            T = min(ref["rows"].shape[0], ep[k]["rows"].shape[0])
            same = (ref["rows"][:T] == ep[k]["rows"][:T]).all() and (ref["roles"][:T] == ep[k]["roles"][:T]).all()
            print(f"seed {s}: {recs[0][0]} vs {k[0]} same rows+roles over {T} updates: {same}")
            if not same:
                bad.append(k)
    print("ALL EPISODE CHECKS PASS" if not bad else f"FAILURES: {bad}")


if __name__ == "__main__":
    main()
