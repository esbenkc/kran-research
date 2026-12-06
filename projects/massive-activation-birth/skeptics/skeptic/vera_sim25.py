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
out = {}
for model in ["inc", "t3"]:
  for kinked in [False, True]:
    for rho in [0.8]:
      for k in [0, 5]:
        nw = 400 if k == 0 else 150
        for name, f in [("B", sB_B), ("C", sB_C)]:
          per_f, per_fp = {}, {}
          for B in range(1, n):
            hf = hfp = 0
            for _ in range(nw):
                dF, dP = draw(B, k, rho, model, kinked)
                pf = ok(f, dF, dL, B)
                hf += pf; hfp += pf and not ok(f, dP, dL, B)
            per_f[int(grid[B])] = hf/nw; per_fp[int(grid[B])] = hfp/nw
          for lab, per in [("F only", per_f), ("F and not placebo", per_fp)]:
            v = np.array(list(per.values())); mx = v.max()
            c4 = sum(math.comb(4, j)*mx**j*(1-mx)**(4-j) for j in (3, 4))
            key = f"{name}|{model}|kink={kinked}|rho={rho}|k={k}|{lab}"
            out[key] = dict(mean=round(float(v.mean()), 4), worst=round(float(mx), 4), worst_birth=int(list(per)[int(v.argmax())]),
                            P3of4_at_worst=round(c4, 4), at_kink=per[int(grid[kink])], per_birth=per)
            print(key, out[key]['mean'], out[key]['worst'], out[key]['worst_birth'], out[key]['P3of4_at_worst'], 'kinkB', per[int(grid[kink])], flush=True)
json.dump(out, open("vera_sim25.json", "w"), indent=1)
