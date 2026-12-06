"""Vera SIM25: frozen null (B) + placebo (PREREG 2(5), Iris #35612) on Bruno's 25-checkpoint Pythia grid (#35607),
no gap fill. Also candidate (C) (weighted, e_i/|dL_i|) as a comparison row. Placebo P has the same smooth decay and
noise scale as F, with noise correlation rho to F; 'kink' adds a generic 6-sd jump to BOTH F and P in the interval
holding Pythia's warmup end (step 1,430). Predicted world: F (not P) drops k local sd inside B.
Series passes iff F passes AND P does not pass. Seeds independent: P(>=3 of 4) from the per-seed rate."""
import numpy as np, json, math, sys
import vera_null_select as V
rng = np.random.default_rng(25)
grid = np.array([0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000,6000,8000,12000,16000,24000,32000,48000,64000,96000,143000], float)
n = len(grid)-1
def sB_B(dF, dL, B):
    others = [i for i in range(1, n) if i != B]
    X = np.c_[np.ones(len(others)), dL[others]]; co = np.linalg.lstsq(X, dF[others], rcond=None)[0]
    e = dF - (co[0] + co[1]*dL); s = np.empty(n)
    for i in [B]+others:
        nb = sorted([j for j in others if j != i], key=lambda j: (abs(j-i), j))[:10]
        r = e[nb]; s[i] = e[i]/np.median(np.abs(r-np.median(r)))
    return s[B], s[others]
def sB_C(dF, dL, B):
    others = [i for i in range(1, n) if i != B]
    w = 1/np.abs(dL[others]); X = np.c_[np.ones(len(others)), dL[others]]*w[:, None]
    co = np.linalg.lstsq(X, dF[others]*w, rcond=None)[0]; s = (dF-(co[0]+co[1]*dL))/np.abs(dL)
    return s[B], s[others]
def ok(f, dF, dL, B):
    sB, so = f(dF, dL, B)
    return len(so) >= 19 and dF[B] < 0 and -sB >= 2*np.percentile(-so, 95) and sB < so.min()
L = V.Lfun(grid); dL = np.diff(L); dFs = np.diff(V.Fs(grid, False)); kink = int(np.searchsorted(grid, 1430))-1
def draw(B, k, rho, model, kinked):
    sd = 0.4*np.abs(dFs)+1e-7
    zc = rng.normal(size=n)
    if model == "t3": zc = rng.standard_t(3, n)
    zf = rng.standard_t(3, n) if model == "t3" else rng.normal(size=n)
    zp = rng.standard_t(3, n) if model == "t3" else rng.normal(size=n)
    a = math.sqrt(1-rho**2)
    dF = dFs + sd*(rho*zc + a*zf); dP = dFs + sd*(rho*zc + a*zp)
    if kinked: dF[kink] -= 6*sd[kink]; dP[kink] -= 6*sd[kink]
    dF[B] -= k*sd[B]
    return dF, dP
