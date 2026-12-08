"""Brute-force check of vera_core on a small random instance (explicit V-dim vectors + numpy QR)."""
import numpy as np, torch
import vera_core as vc

vc.V = 3000; vc.CH = 700
V = vc.V
rng = np.random.default_rng(0)
ET = rng.normal(size=(V + 5, 40)).astype(np.float32) + 0.3
ES = (0.5 * ET[:, :30] + rng.normal(size=(V + 5, 30))).astype(np.float32)
XS = rng.normal(size=(500, 30)).astype(np.float32)
XT = rng.normal(size=(500, 40)).astype(np.float32)

span = vc.TeacherSpan(ET)
Min, Mtot = vc.gram_terms(span, ES)
ins, tot = vc.per_position_energy(XS, Min, Mtot)
fp = vc.full_pass(span, ES, XS, XT, batch=64, perm_span=vc.TeacherSpan(ET[rng.permutation(V)]))

# brute force
C = np.eye(V) - 1.0 / V
Q, _ = np.linalg.qr(C @ ET[:V].astype(np.float64))
c = XS.astype(np.float64) @ ES[:V].T.astype(np.float64) @ C
r = c - (c @ Q) @ Q.T
share_bf = (r ** 2).sum() / (c ** 2).sum()
share_gram = 1 - ins.sum() / tot.sum()
share_fp = fp["outside"].sum() / fp["total"].sum()
zt = XT.astype(np.float64) @ ET[:V].T.astype(np.float64)
pt = np.exp(zt - zt.max(1, keepdims=True)); pt /= pt.sum(1, keepdims=True)
w_bf = (pt * r ** 2).sum() / (pt * c ** 2).sum()
heads = fp["head"].sum() + fp["tail"].sum()
print("share brute", share_bf, "gram", share_gram, "fullpass", share_fp)
print("weighted brute", w_bf, "fullpass", fp["w_out"].sum() / fp["w_tot"].sum())
print("head+tail - outside", heads - fp["outside"].sum(), "perm share", fp["out_perm"].sum() / fp["total"].sum(),
      "analytic", 1 - 40 / V)
# head size brute for position 0
p0 = pt[0]; o = np.argsort(-p0, kind="stable"); k0 = int(np.searchsorted(np.cumsum(p0[o]), 0.99) + 1)
print("head size pos0 brute", k0, "fullpass", fp["nhead"][0])
assert abs(share_bf - share_gram) < 1e-9 and abs(share_bf - share_fp) < 1e-5
