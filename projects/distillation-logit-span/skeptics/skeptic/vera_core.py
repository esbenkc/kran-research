"""Vera's independent share/KL/head-tail math (own derivation; no build code read).

Logits z = E n(h) over V = ids 0..151,642 (tied head, no bias). Centring c(z) = C z, C = I - 11^T/V, so
c(z) = (C E) n(h) =: Ec n(h): centred logits live in col(Ec). Teacher projector P_T onto col(Ec_T):
    ||P_T c||^2 = c^T Ec_T G_T^{-1} Ec_T^T c,   G_T = Ec_T^T Ec_T  (1024 x 1024).
For a student c = Ec_S x:  inside = x^T A^T G_T^{-1} A x  with  A = Ec_T^T Ec_S,
                           total  = x^T (Ec_S^T Ec_S) x.
Centred Grams without a centred copy: Ec_A^T Ec_B = A^T B - V m_A m_B^T  (m = column mean over V rows).
So the primary share needs no 151k vectors and no QR (build's route is a float64 QR; mine is Cholesky
on the Gram matrix: an independent path to the same projector).
The full-vector pass (head/tail S1, weighted S2, KL S3) builds r = c - P_T c per batch explicitly.
"""
import numpy as np
import torch

V = 151643
CH = 16384


def as_t(E):
    E = torch.as_tensor(np.asarray(E[:V]) if not torch.is_tensor(E) else E[:V])
    return E


def colmean(E):
    return E.double().sum(0) / V if E.shape[0] == V else None


def cgram(A, B):
    """Centred Gram Ec_A^T Ec_B in float64, row-chunked. A, B: V x d float32 tensors."""
    G = torch.zeros(A.shape[1], B.shape[1], dtype=torch.float64)
    sa = torch.zeros(A.shape[1], dtype=torch.float64); sb = torch.zeros(B.shape[1], dtype=torch.float64)
    for i in range(0, V, CH):
        a = A[i:i + CH].double(); b = B[i:i + CH].double()
        G += a.T @ b; sa += a.sum(0); sb += b.sum(0)
    return G - torch.outer(sa, sb) / V


def cgram_rows(A, idx, B):
    """Centred Gram of A[idx] (rows permuted) with B, without materialising A[idx]."""
    G = torch.zeros(A.shape[1], B.shape[1], dtype=torch.float64)
    sa = torch.zeros(A.shape[1], dtype=torch.float64); sb = torch.zeros(B.shape[1], dtype=torch.float64)
    for i in range(0, V, CH):
        a = A[idx[i:i + CH]].double(); b = B[i:i + CH].double()
        G += a.T @ b; sa += a.sum(0); sb += b.sum(0)
    return G - torch.outer(sa, sb) / V


class TeacherSpan:
    def __init__(self, ET):
        self.E = as_t(ET)
        self.m = sum(self.E[i:i + CH].double().sum(0) for i in range(0, V, CH)) / V
        self.G = cgram(self.E, self.E)
        self.L = torch.linalg.cholesky(self.G)

    def solve(self, B):
        return torch.cholesky_solve(B, self.L)


def gram_terms(span, ES):
    """Quadratic forms (inside, total) for a model with unembedding ES (V x dS)."""
    ES = as_t(ES)
    A = cgram(span.E, ES)                           # dT x dS
    Min = A.T @ span.solve(A)
    Mtot = cgram(ES, ES)
    return Min, Mtot


def per_position_energy(X, Min, Mtot, ch=8192):
    X = np.asarray(X)
    ins, tot = [], []
    for i in range(0, X.shape[0], ch):
        x = torch.as_tensor(np.asarray(X[i:i + ch], dtype=np.float64))
        ins.append(((x @ Min) * x).sum(1)); tot.append(((x @ Mtot) * x).sum(1))
    return torch.cat(ins).numpy(), torch.cat(tot).numpy()


def full_pass(span, ES, XS, XT, batch=128, dev="cpu", perm_span=None):
    """Per position: total ||c||^2, outside ||r||^2, head/tail parts, p-weighted outside/total,
    KL(p_T || p_S), head size, and (optional) outside w.r.t. a second span."""
    hp = torch.float64 if dev == "cpu" else torch.float32
    ES = as_t(ES).float(); mS = (sum(ES[i:i + CH].double().sum(0) for i in range(0, V, CH)) / V).float().to(dev)
    ES = ES.to(dev); ET = span.E.float().to(dev); mT = span.m.float().to(dev)
    Ginv = torch.cholesky_inverse(span.L).float().to(dev)
    spans = [(ET, mT, Ginv)]
    if perm_span is not None:
        spans.append((perm_span.E.float().to(dev), perm_span.m.float().to(dev),
                      torch.cholesky_inverse(perm_span.L).float().to(dev)))
    keys = ("total", "outside", "head", "tail", "w_out", "w_tot", "kl", "nhead", "out_perm", "tot_head")
    out = {k: [] for k in keys}
    XS = torch.as_tensor(np.asarray(XS)); XT = torch.as_tensor(np.asarray(XT))
    ar = torch.arange(V, device=dev)
    for i in range(0, XS.shape[0], batch):
        xs = XS[i:i + batch].float().to(dev); xt = XT[i:i + batch].float().to(dev)
        zs = xs @ ES.T
        c = zs - (xs @ mS)[:, None]                  # centred student logits
        res = []
        for (E2, m2, Gi) in spans:
            coef = (c @ E2 - c.sum(1, keepdim=True) * m2[None]) @ Gi   # Ec2^T c = E2^T c - m2 * sum(c); sum(c)=0
            proj = coef @ E2.T - (coef @ m2)[:, None]
            res.append(c - proj)
        r = res[0]
        zt = xt @ ET.T
        lpt = torch.log_softmax(zt.to(hp), 1); lps = torch.log_softmax(zs.to(hp), 1)
        pt = lpt.exp()
        kl = (pt * (lpt - lps)).sum(1)
        order = torch.sort(-pt, dim=1, stable=True).indices
        cum = torch.gather(pt, 1, order).cumsum(1)
        k = (cum < 0.99).sum(1) + 1
        rank = torch.empty_like(order); rank.scatter_(1, order, ar.expand_as(order))
        head = rank < k[:, None]
        r2 = r.to(hp) ** 2; c2 = c.to(hp) ** 2
        out["total"].append(c2.sum(1).cpu()); out["outside"].append(r2.sum(1).cpu())
        out["head"].append((r2 * head).sum(1).cpu()); out["tail"].append((r2 * ~head).sum(1).cpu()); out["tot_head"].append((c2 * head).sum(1).cpu())
        out["w_out"].append((pt * r2).sum(1).cpu()); out["w_tot"].append((pt * c2).sum(1).cpu())
        out["kl"].append(kl.cpu()); out["nhead"].append(k.cpu())
        if perm_span is not None:
            out["out_perm"].append((res[1].to(hp) ** 2).sum(1).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


def doc_bootstrap(num, den, docs, n=10000, seed=1208, extra=None):
    """95% percentile bootstrap over documents of sum(num)/sum(den); extra=(num2, den2) -> ratio of shares."""
    u, inv = np.unique(docs, return_inverse=True)
    D = len(u)
    sn = np.bincount(inv, num, D); sd = np.bincount(inv, den, D)
    if extra is not None:
        sn2 = np.bincount(inv, extra[0], D); sd2 = np.bincount(inv, extra[1], D)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, D, D), minlength=D) for _ in range(n)]).astype(float)
    s = (W @ sn) / (W @ sd)
    if extra is not None:
        s = s / ((W @ sn2) / (W @ sd2))
    return np.percentile(s, [2.5, 97.5])


def t_interval(x, t=4.303):
    x = np.asarray(x, float)
    m = x.mean(); h = t * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h
