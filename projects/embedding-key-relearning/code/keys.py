"""Secret per-token input keys on the frozen public table E (V x d).

Every key maps each public row E[t] to a keyed row T[t] = k(E[t]); the model only ever sees T[idx].
Kinds (secret seeds offset per kind so no two kinds share a draw):
  rot       T = E R^T, R = Haar(1000 + s)                         (bit-equal to the parent build)
  coupling  T = c * Q2 [y1; y2], an exactly invertible 2-layer map:
              z = Q1 e, (z1, z2) = halves of z
              y2 = z2 + amp * B1 sin(w * A1 z1)
              y1 = z1 + amp * B2 sin(w * A2 y2)
            Q1, Q2 Haar; A1, A2 (h x h) N(0, 2/h ... see scale below); B1, B2 (h x h); h = d/2;
            c = 1/sqrt(1 + amp^2) keeps the mean row norm near the plain table's (public constant).
            Inverse: z1 = y1 - amp B2 sin(w A2 y2); z2 = y2 - amp B1 sin(w A1 z1); e = Q1^T z.
  table     T = Gaussian (V x d) / sqrt(d), seed 5000 + s: a fully secret random table (limit key).
w (frequency) and amp are PUBLIC (Kerckhoffs: the family is known, the draws are secret).
"""
import math
import torch

from model import haar_orthogonal


def coupling_weights(d, seed, amp):
    """A1, A2 scaled so A z has entries of std ~1/sqrt(2) for rows of norm ~1; B so the added term has the
    same per-coordinate variance as z2 times amp^2 (sin features have variance ~1/2)."""
    h = d // 2
    g = torch.Generator().manual_seed(4000 + seed)
    A1 = torch.randn(h, h, generator=g)
    A2 = torch.randn(h, h, generator=g)
    B1 = torch.randn(h, h, generator=g) * math.sqrt(2.0 / (h * d))
    B2 = torch.randn(h, h, generator=g) * math.sqrt(2.0 / (h * d))
    return A1, B1, A2, B2


def coupling_apply(E, Q1, Q2, A1, B1, A2, B2, w, amp):
    """E (..., V, d); matrices may carry a leading group dim K matching E's (or E shared)."""
    d = Q1.shape[-1]
    h = d // 2
    sw = w * math.sqrt(2.0)  # A z has std ~ 1/sqrt(2) per entry, so the sin argument has std ~ w
    mT = lambda M: M.transpose(-1, -2)
    z = E @ mT(Q1)
    z1, z2 = z[..., :h], z[..., h:]
    y2 = z2 + amp * torch.sin(sw * (z1 @ mT(A1))) @ mT(B1)
    y1 = z1 + amp * torch.sin(sw * (y2 @ mT(A2))) @ mT(B2)
    return torch.cat([y1, y2], -1) @ mT(Q2) / math.sqrt(1.0 + amp * amp)


def coupling_inverse(T, Q1, Q2, A1, B1, A2, B2, w, amp):
    d = Q1.shape[-1]
    h = d // 2
    sw = w * math.sqrt(2.0)
    mT = lambda M: M.transpose(-1, -2)
    y = (T * math.sqrt(1.0 + amp * amp)) @ Q2
    y1, y2 = y[..., :h], y[..., h:]
    z1 = y1 - amp * torch.sin(sw * (y2 @ mT(A2))) @ mT(B2)
    z2 = y2 - amp * torch.sin(sw * (z1 @ mT(A1))) @ mT(B1)
    return torch.cat([z1, z2], -1) @ Q1


def make_key(kind, d, seed, E, w=4.0, amp=1.1):
    """Returns (T, params dict). T = the keyed table (V x d, float32)."""
    if kind == "rot":
        R = haar_orthogonal(d, 1000 + seed)
        return E @ R.T, {"kind": kind, "R": R}
    if kind == "coupling":
        Q1, Q2 = haar_orthogonal(d, 2000 + seed), haar_orthogonal(d, 3000 + seed)
        A1, B1, A2, B2 = coupling_weights(d, seed, amp)
        T = coupling_apply(E.double(), Q1.double(), Q2.double(), A1.double(), B1.double(), A2.double(), B2.double(), w, amp).float()
        return T, {"kind": kind, "Q1": Q1, "Q2": Q2, "A1": A1, "B1": B1, "A2": A2, "B2": B2, "w": w, "amp": amp}
    if kind == "table":
        g = torch.Generator().manual_seed(5000 + seed)
        T = torch.randn(E.shape[0], d, generator=g) / math.sqrt(d)
        return T, {"kind": kind}
    raise ValueError(kind)


def linear_r2(T, E):
    """R^2 of the best affine fit of the keyed rows T on the public rows E (1 = a linear key)."""
    X = torch.cat([E.double(), torch.ones(E.shape[0], 1, dtype=torch.float64)], 1)
    W = torch.linalg.lstsq(X, T.double()).solution
    res = T.double() - X @ W
    return float(1 - (res ** 2).sum() / ((T.double() - T.double().mean(0)) ** 2).sum())


def pc_start(T, c, seed=777):
    """Positive-control start (PREREG 2(5)): the true keyed table plus sigma * Z, sigma = c x RMS entry of T,
    Z ~ N(0, 1) entries from a fixed generator (the same Z for every seed and every c)."""
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(T.shape, generator=g)
    return T + c * T.pow(2).mean().sqrt() * Z
