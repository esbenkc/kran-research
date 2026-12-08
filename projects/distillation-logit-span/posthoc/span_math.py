"""Exact outside-span share from small Gram matrices (Iris).

Logits of a tied-embedding model over the V regular ids: z = E n, n = final-RMSNorm output (gain folded in).
Centred: c = C E n, C = I - 11^T/V.  Teacher span = col(A), A = C E_T.  Student map B = C E_S.

||P_T B n||^2 = n^T G_BA G_AA^{-1} G_BA^T n,   with G_BA = B^T A = E_S^T C E_T,  G_AA = E_T^T C E_T
||B n||^2     = n^T G_BB n,                    with G_BB = E_S^T C E_S

So over held-out positions with second moment N = sum_t n_t n_t^T:
    share = 1 - tr(M N) / tr(G_BB N),  M = G_BA G_AA^{-1} G_BA^T          (ratio of sums, exact)
No 151k-dim logit ever needs to be formed; only d x d matrices and N.

F4 (frozen-head L2 optimum): x_t = P_S A n_T,t = B w_t with w_t = G_BB^{-1} G_BA^T... see s_proj().
"""
import numpy as np

V_REG = 151643


def grams(E_S, E_T, chunk=16384):
    """float64 Gram matrices of the centred embeddings, built in row chunks. E_* are (V, d) arrays (any float)."""
    dS, dT = E_S.shape[1], E_T.shape[1]
    SS = np.zeros((dS, dS)); TT = np.zeros((dT, dT)); ST = np.zeros((dS, dT))
    sS = np.zeros(dS); sT = np.zeros(dT)
    V = E_S.shape[0]
    for i in range(0, V, chunk):
        a = np.asarray(E_S[i:i + chunk], dtype=np.float64)
        b = np.asarray(E_T[i:i + chunk], dtype=np.float64)
        SS += a.T @ a; TT += b.T @ b; ST += a.T @ b
        sS += a.sum(0); sT += b.sum(0)
    # E^T C F = E^T F - (E^T 1)(1^T F)/V
    G_BB = SS - np.outer(sS, sS) / V
    G_AA = TT - np.outer(sT, sT) / V
    G_BA = ST - np.outer(sS, sT) / V
    return G_BB, G_AA, G_BA


def inside_operator(G_AA, G_BA):
    """M = G_BA G_AA^{-1} G_BA^T (symmetric), via a Cholesky solve."""
    L = np.linalg.cholesky(G_AA)
    X = np.linalg.solve(L, G_BA.T)  # L^{-1} G_BA^T
    return X.T @ X


def share(N, G_BB, M):
    """Outside share for hidden second moment N (d_S x d_S)."""
    return 1.0 - np.trace(M @ N) / np.trace(G_BB @ N)


def s_proj(N_T, G_BB, G_AA, G_BA, M):
    """F4: share of P_S c(z_T), the L2-closest point in the untouched student's span to the teacher logits.
    c(z_T) = A n_T.  P_S A n_T = B w with w = G_BB^{-1} B^T A n_T = G_BB^{-1} G_BA n_T.
    Second moment of w: W = G_BB^{-1} G_BA N_T G_BA^T G_BB^{-1}; then share(W) in the student's coordinates."""
    K = np.linalg.solve(G_BB, G_BA)  # d_S x d_T
    W = K @ N_T @ K.T
    return share(W, G_BB, M)


if __name__ == "__main__":
    # Brute-force check on a small random instance (explicit V-dim vectors, QR projectors).
    rng = np.random.default_rng(0)
    V, dS, dT, T = 3000, 24, 32, 500
    shared = rng.standard_normal((V, 10))
    E_T = np.hstack([shared, rng.standard_normal((V, dT - 10))]) + 0.3
    E_S = np.hstack([shared @ rng.standard_normal((10, 10)), rng.standard_normal((V, dS - 10))]) - 0.2
    nS = rng.standard_normal((T, dS)) * rng.uniform(0.2, 3, dS)
    nT = rng.standard_normal((T, dT))
    C = np.eye(V) - 1.0 / V
    A, B = C @ E_T, C @ E_S
    QT, _ = np.linalg.qr(A); QS, _ = np.linalg.qr(B)
    Z = (B @ nS.T)                          # V x T centred student logits
    out = Z - QT @ (QT.T @ Z)
    brute = (out ** 2).sum() / (Z ** 2).sum()
    G_BB, G_AA, G_BA = grams(E_S, E_T, chunk=700)
    M = inside_operator(G_AA, G_BA)
    fast = share(nS.T @ nS, G_BB, M)
    ZT = A @ nT.T; X = QS @ (QS.T @ ZT); outX = X - QT @ (QT.T @ X)
    brute_p = (outX ** 2).sum() / (X ** 2).sum()
    fast_p = s_proj(nT.T @ nT, G_BB, G_AA, G_BA, M)
    print(f"share brute {brute:.12f} fast {fast:.12f} |diff| {abs(brute - fast):.2e}")
    print(f"s_proj brute {brute_p:.12f} fast {fast_p:.12f} |diff| {abs(brute_p - fast_p):.2e}")
    assert abs(brute - fast) < 1e-9 and abs(brute_p - fast_p) < 1e-9
    print("OK")
