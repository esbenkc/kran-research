"""BLIND ladder rungs: my own ladder delta (trigger-size solve, raw delta rescaled per row to k% x ||h_r||) vs the
build's frozen pools for read candidates (5 tails) and null draws 0/29. CPU only. Reuses vera_delta_diff's helpers."""
import re
import sys
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]
import vera_delta_diff as V  # prints its own T1 table on import
PROJ = V.PROJ
worst = 1.0
for tail in ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7", "CF_s8", "CF_s9"]:
    z = np.load(PROJ / f"frozen/pools/{tail}.npz")
    Vv = V.v1s(tail)
    for nm, off in zip(z["names"], z["offsets"]):
        m = re.match(r"read_(q|k|v)_(pos|neg)_B([\d.]+)$", str(nm))
        if not m:
            continue
        k = float(m.group(3)) / 100
        cands = [V.solve(sg * Vv[m.group(1)], V.s) for sg in (1, -1)]
        mine = max(cands, key=lambda x: off[2] @ x[2])
        mine = mine * (k * np.linalg.norm(V.h, axis=1) / np.linalg.norm(mine, axis=1))[:, None]
        cos = min(off[r] @ mine[r] / np.linalg.norm(off[r]) / np.linalg.norm(mine[r]) for r in range(3))
        rat = [np.linalg.norm(off[r]) / np.linalg.norm(mine[r]) for r in range(3)]
        worst = min(worst, cos)
        if abs(max(rat) - 1) > 1e-4 or abs(min(rat) - 1) > 1e-4 or cos < 0.99999:
            print("MISMATCH", tail, nm, cos, rat)
print("BLIND read candidates: min cos over rows/tails/rungs =", round(worst, 7))
sh = np.load(PROJ / "frozen/pools/shared.npz")
names = list(sh["names"])
for j in (0, 29):
    zz = np.random.default_rng(1210 * 10 ** 6 + 10 ** 5 + j).standard_normal((3, 4096))
    zz /= np.linalg.norm(zz, axis=1, keepdims=True)
    for kk in ("0.1", "0.3", "1", "3"):
        for slot, vv in zip("qkv", zz):
            for sg, sn in ((1, "pos"), (-1, "neg")):
                off = sh["offsets"][names.index(f"null{j:02d}_{slot}_{sn}_B{kk}")]
                mine = V.solve(sg * vv, V.s)
                mine = mine * (float(kk) / 100 * np.linalg.norm(V.h, axis=1) / np.linalg.norm(mine, axis=1))[:, None]
                c = min(off[r] @ mine[r] / np.linalg.norm(off[r]) / np.linalg.norm(mine[r]) for r in range(3))
                if c < 0.99999:
                    print("NULL MISMATCH", j, kk, slot, sn, c)
print("BLIND null draws 0 and 29 checked at 4 rungs x 6 candidates")
