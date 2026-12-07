"""Vera: numeric check of the post's two displayed equations (_notes/embedding-key-relearning.md lines 106, 112).
(1) g(T) = (L(E) - L(T)) / (L(E) - L(K(E))): my evaluation of build's saved tables gives build's g to 4 decimals
    (vera_rebuild_theta.json, 9 cells). Re-checked here from that file.
(2) g_F(N) = 1 - (1/Delta) sum_t f_t min(d/(2 n_t), Delta): vera_forecast.py evaluates it; F equals forecasts.json."""
import json
from vera_forecast import setup, F_of
r = json.load(open("vera_rebuild_theta.json"))
worst = max(abs(g - r[s]["build_g"][str(N)] if str(N) in r[s]["build_g"] else abs(g - r[s]["build_g"][N]))
            for s in r for N, g in r[s]["cells"])
print("eq (1): max |my g - build g| over 9 cells =", f"{worst:.2e}")
fc = json.load(open("../../kran-research/projects/embedding-key-relearning/data/forecasts.json"))
pool, f = setup("/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin")
for name, v in fc["cells"].items():
    mine, _ = F_of(pool, f, v["delta"])
    print(f"eq (2): {name} Delta {v['delta']:.4f} F(file) {v['F']} F(mine) {mine} {'OK' if mine == v['F'] else 'DIFF'}")
