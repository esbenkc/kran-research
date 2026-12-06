"""Vera: post-norm squared share per row (0,1,2) of a law-layout planted cue h_r + a*||h_r||*u_r (own code)."""
import numpy as np, sys
sys.path.insert(0, '.')
from vera_offset_geometry import load_tensor, rmsnorm, bf16_to_f32, INP, P, T, H
import os
w = load_tensor("model.layers.34.input_layernorm.weight")
he = bf16_to_f32(np.load(os.path.join(INP, "eager_rec_tail.npy"))).reshape(P, T, H)[:64, :3].astype(np.float64)
rng = np.random.default_rng(0)
for k in range(4):
    u = rng.standard_normal((3, H)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    a = 0.01
    hp = he + a * np.linalg.norm(he, axis=-1, keepdims=True) * u
    d = rmsnorm(hp, w) - rmsnorm(he, w)
    sq = (d ** 2).sum(-1).mean(0)
    print(k, np.round(sq / sq.sum(), 4))
