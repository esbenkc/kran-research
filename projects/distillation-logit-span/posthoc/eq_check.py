"""Numeric check of the post's two displayed equations (Iris).

(1) s = sum_t ||(I - P_T) c_t||^2 / sum_t ||c_t||^2 with c_t = centred E_S n_t and P_T the projector on the centred
    teacher table, computed three ways: explicit V-dim vectors with a QR projector, the per-position loop, and the
    Gram identity of span_math.py.
(2) The head/tail split: sum_t ||(I-P_T)c_t||^2 = sum_t sum_{v in H_t} [.]_v^2 + sum_t sum_{v not in H_t} [.]_v^2,
    with H_t the fewest ids holding >= 99% of the teacher's softmax mass at t (stable sort, ties by smaller id).
Run: python eq_check.py   (numpy only)
"""
import numpy as np
from span_math import grams, inside_operator, share

rng = np.random.default_rng(1208)
V, dS, dT, T = 4000, 24, 32, 300
E_T = rng.standard_normal((V, dT)) * 0.5 + 0.1
E_S = np.hstack([E_T[:, :12] @ rng.standard_normal((12, 12)), rng.standard_normal((V, dS - 12))])
nS = rng.standard_normal((T, dS)); nT = rng.standard_normal((T, dT)) * 2

C = np.eye(V) - 1.0 / V
Q, _ = np.linalg.qr(C @ E_T)
Z = (C @ E_S @ nS.T).T                      # T x V centred student logits
R = Z - (Z @ Q) @ Q.T                       # outside-span residuals
s_vec = (R ** 2).sum() / (Z ** 2).sum()
s_loop = sum((R[t] ** 2).sum() for t in range(T)) / sum((Z[t] ** 2).sum() for t in range(T))
G_BB, G_AA, G_BA = grams(E_S, E_T, chunk=1000)
s_gram = share(nS.T @ nS, G_BB, inside_operator(G_AA, G_BA))
print(f"(1) s explicit {s_vec:.12f}  loop {s_loop:.12f}  gram {s_gram:.12f}")
assert abs(s_vec - s_loop) < 1e-12 and abs(s_vec - s_gram) < 1e-10

zt = nT @ E_T.T
p = np.exp(zt - zt.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
head = np.zeros_like(p, bool)
for t in range(T):
    order = np.argsort(-p[t], kind="stable")
    k = int(np.searchsorted(np.cumsum(p[t][order]), 0.99) + 1)
    head[t, order[:k]] = True
total = (R ** 2).sum(); h = (R ** 2 * head).sum(); tl = (R ** 2 * ~head).sum()
print(f"(2) numerator {total:.12f} = head {h:.12f} + tail {tl:.12f}; |diff| {abs(total - h - tl):.1e}; "
      f"median head size {int(np.median(head.sum(1)))}")
assert abs(total - h - tl) < 1e-9 * total
print("OK")
