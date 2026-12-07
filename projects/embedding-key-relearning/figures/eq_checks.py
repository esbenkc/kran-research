"""Numeric checks of the post's two displayed equations (Selma, written from the post text, not from the run code).

(1) g(T) = (L(E) - L(T)) / (L(E) - L(K(E)))  -> recompute every saved cell's gap_closed from its three losses.
(2) g_F(N) = 1 - (1/Delta) sum_t f_t min(d / (2 n_t(N)), Delta), unseen rows cost Delta
    -> own implementation from the parent's val.bin; compare with data/forecasts.json (g_F_at and F) for every model.
Run: VAL_BIN=<parent val.bin> python figures/eq_checks.py   (writes figures/eq_checks.out via stdout redirect)
"""
import glob, json, os
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V, d = 4096, 128

# (1) gap closed
worst = 0.0
n = 0
for path in sorted(glob.glob(f"{P}/data/attacks/*/*/attack_*.json")):
    r = json.load(open(path))
    for c in r.get("cells", []):
        if c["gap_closed"] != c["gap_closed"]:
            continue
        g = (r["L_ref"] - c["L_att"]) / (r["L_ref"] - r["L_true"])
        worst = max(worst, abs(g - c["gap_closed"]))
        n += 1
print(f"(1) g recomputed from (L(E), L(T), L(K(E))) on {n} saved cells: max |diff| = {worst:.2e}")

# (2) counting forecast, written from the displayed formula
val = np.fromfile(os.environ.get("VAL_BIN", "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin"), dtype=np.uint16)
half = len(val) // 2
pool, held = val[:half], val[half:half + 262144]
f = np.bincount(held, minlength=V) / len(held)          # f_t: share of held-out input positions with token t


def gF(N, Delta):
    nt = np.bincount(pool[:N], minlength=V)
    cost = np.full(V, Delta)                             # unseen row: full gap
    seen = nt > 0
    cost[seen] = np.minimum(d / (2.0 * nt[seen]), Delta)
    return 1.0 - (f * cost).sum() / Delta


grid = np.unique(np.round(2 ** (10 + 0.01 * np.arange(1121))).astype(int))
fc = json.load(open(f"{P}/data/forecasts.json"))["cells"]
for name, c in fc.items():
    D = c["delta"]
    dg = max(abs(gF(int(N), D) - g) for N, g in c["g_F_at"].items())
    gs = np.array([gF(int(N), D) for N in grid])
    F = int(grid[np.argmax(gs >= 0.9)])
    print(f"(2) {name}: Delta {D:.4f}  my F {F:,}  file F {c['F']:,}  match {F == c['F']}  max |g_F diff| on 18 grid N = {dg:.2e}")
