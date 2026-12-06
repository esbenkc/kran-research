"""Vera: Tove's null selection (#35530, PREREG 2(5)): candidate (A) local-window OLS vs (B) rolling-MAD scaled
residuals, on the frozen Pythia and Olmicro grids WITH the gap fill of 2(1), heteroscedastic null worlds and
predicted worlds (a step drop in F inside B of k local noise sd). Pass rule = PREREG 2(5) verbatim.
Noise models: 'inc' = independent interval noise sd = s*|dF_smooth_i| (Felix); 'ckpt' = checkpoint noise
sd_t = s*|dF_s/dlog t|(t) (Tove's per-log-step change; gives anti-correlated neighbours); 't3' = inc with t3 tails;
'misfit' = inc + F also falls with log-step (linear-in-dL fit is wrong)."""
import numpy as np, json, math
rng = np.random.default_rng(12)
GRIDS = {
 "pythia": [0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000,5000,6000,8000,10000,12000,16000,20000,24000,
            32000,40000,48000,64000,80000,96000,112000,128000,143000],
 "olmicro": [0]+[k*1000 for k in range(1,11)]+[12000,14000,16000,20000,24000,28000,32000,40000,48000,64000,
            80000,96000,112000,128000,144000,161186]}
def Lfun(t): return 3.0 + 7.9/(1+(np.asarray(t,float)/300)**0.8)
def Fs(t, misfit): t=np.asarray(t,float); return 0.30 + 0.01*(Lfun(t)-3.0) - misfit*0.002*np.log1p(t)
def dFs_dlogt(t, misfit):
    t=np.asarray(t,float); e=1e-3; return (Fs(t*np.exp(e)+1e-9,misfit)-Fs(t,misfit))/e

def fill(grid, b):
    """PREREG 2(1) gap fill: B's interval wider than native spacing (1,000 after step 1,000) -> insert natives."""
    g = list(grid); i = int(np.searchsorted(g, b, side='left')) - 1  # interval (g[i], g[i+1]] containing b
    t1, t2 = g[i], g[i+1]
    if t1 >= 1000 and t2 - t1 > 1000:
        ins = list(range(t1+1000, t2, 1000)); g = g[:i+1] + ins + g[i+1:]
    return np.array(g, float)

def scores(dF, dL, B, cand):
    n = len(dF); others = [i for i in range(1, n) if i != B]
    if cand == "A":
        W = sorted(others, key=lambda i: (abs(i-B), i))[:30]
        X = np.c_[np.ones(len(W)), dL[W]]; co = np.linalg.lstsq(X, dF[W], rcond=None)[0]
        e = dF - (co[0] + co[1]*dL); return e[B], e[W]
    X = np.c_[np.ones(len(others)), dL[others]]; co = np.linalg.lstsq(X, dF[others], rcond=None)[0]
    e = dF - (co[0] + co[1]*dL); s = np.empty(n)
    for i in [B] + others:
        nb = sorted([j for j in others if j != i], key=lambda j: (abs(j-i), j))[:10]
        r = e[nb]; s[i] = e[i] / np.median(np.abs(r - np.median(r)))
    return s[B], s[others]

def passes(dF, dL, B, cand):
    sB, so = scores(dF, dL, B, cand)
    if len(so) < 19: return False
    return bool(dF[B] < 0 and sB <= 2*np.percentile(so, 5) and sB < so.min())

def world(g, b, model, s, k, misfit):
    t = g; L = Lfun(t); F = Fs(t, misfit)
    dFs = np.diff(F); dL = np.diff(L)
    B = int(np.searchsorted(t, b, side='left')) - 1
    if model in ("inc", "t3", "misfit"):
        sd = s*np.abs(dFs) + 1e-7
        z = rng.standard_t(3, len(sd)) if model == "t3" else rng.normal(size=len(sd))
        dF = dFs + sd*z; loc = sd[B]
    else:  # ckpt
        sdt = s*np.abs(dFs_dlogt(np.maximum(t, 1), misfit)) * 0.3 + 1e-7
        Fn = F + sdt*rng.normal(size=len(t)); dF = np.diff(Fn); loc = math.hypot(sdt[B], sdt[B+1])
    dF = dF.copy(); dF[B] -= k*loc
    return dF, dL, B

def main():
  out = {}
  for series, grid in GRIDS.items():
      births = [(grid[i]+grid[i+1])/2 if grid[i+1]-grid[i] <= 1000 else grid[i] + 0.37*(grid[i+1]-grid[i])
                for i in range(1, len(grid)-1)]
      births = [b for b in births if b > 1]  # B at (1,2] etc
      for model in ["inc", "ckpt", "t3", "misfit"]:
          for k in [0, 3, 5]:
              nw = 400 if k == 0 else 150
              for cand in ["A", "B"]:
                  per = {}
                  for b in births:
                      g = fill(grid, b)
                      per[int(b)] = float(np.mean([passes(*world(g, b, model, 0.4, k, model == "misfit"), cand) for _ in range(nw)]))
                  v = np.array(list(per.values()))
                  key = f"{series}|{model}|k{k}|{cand}"
                  out[key] = {"mean": round(float(v.mean()), 4), "max": round(float(v.max()), 4),
                              "argmax_birth": int(list(per)[int(v.argmax())]), "per_birth": per}
                  print(key, out[key]["mean"], out[key]["max"], out[key]["argmax_birth"], flush=True)
  json.dump(out, open("vera_null_select.json", "w"), indent=1)

if __name__ == "__main__":
    main()
