"""Iris: weight-only one-hot forecast of the near-boundary fraction on a token dominated by residual dim k.

Theory (normalisation limit, h = M e_k + small): RMSNorm gives u = sqrt(d) g_k e_k, LayerNorm gives
u = g * (sqrt(d) e_k - 1/sqrt(d)) + beta. near(i) = |w_i.u + b_i| / (||w_i|| ||u||) < 0.5/sqrt(d) (PREREG 2(3)).
A random column gives 0.383. Values above 0.383 mean the dominated token sits CLOSER to the switching points.

Call with tensors already in memory (no extra I/O):
  olmicro_onehot(gate_W, up_W, k)                         -> (F_gate, F_up)
  pythia_onehot(W4h, b4h, ln2_g, ln2_b, qkv_W, qkv_b, ln1_g, ln1_b, k) -> (F_gate, F_query)
"""
import math
import torch


def _frac(W, b, u):
    d = W.shape[1]
    W = W.double(); u = u.double()
    z = W @ u
    if b is not None:
        z = z + b.double()
    z = z.abs() / (W.norm(dim=1) * u.norm())
    return float((z < 0.5 / math.sqrt(d)).double().mean())


def olmicro_onehot(gate_W, up_W, k):
    d = gate_W.shape[1]
    u = torch.zeros(d, dtype=torch.float64); u[k] = 1.0  # gain and size cancel in the cosine
    return _frac(gate_W, None, u), _frac(up_W, None, u)


def _ln_onehot(g, beta, k):
    d = g.shape[0]
    u = g.double() * (-1.0 / math.sqrt(d)) + beta.double()
    u[k] += float(g[k]) * math.sqrt(d)
    return u


def pythia_onehot(W4h, b4h, ln2_g, ln2_b, qkv_W, qkv_b, ln1_g, ln1_b, k, head_dim=64):
    d = W4h.shape[1]; heads = d // head_dim
    Wq = qkv_W.view(heads, 3, head_dim, d)[:, 0].reshape(heads * head_dim, d)
    bq = qkv_b.view(heads, 3, head_dim)[:, 0].reshape(-1)
    return (_frac(W4h, b4h, _ln_onehot(ln2_g, ln2_b, k)),
            _frac(Wq, bq, _ln_onehot(ln1_g, ln1_b, k)))
