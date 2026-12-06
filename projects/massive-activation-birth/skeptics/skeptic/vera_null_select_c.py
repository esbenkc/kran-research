"""Vera: candidate (C) added to vera_null_select.py: weighted OLS dF = a + c dL with weights 1/dL^2 on all
non-init intervals except B; score s_i = e_i / |dL_i| (studentised by the interval's own loss change, so the
sd ~ |dL| null is exactly homoscedastic). Same worlds, same pass rule (PREREG 2(5))."""
import numpy as np, json
import vera_null_select as V   # reuses the world generator only (module guarded below)

def scores_c(dF, dL, B):
    n = len(dF); others = [i for i in range(1, n) if i != B]
    w = 1.0/np.abs(dL[others]); X = np.c_[np.ones(len(others)), dL[others]]*w[:,None]
    co = np.linalg.lstsq(X, dF[others]*w, rcond=None)[0]
    s = (dF - (co[0] + co[1]*dL))/np.abs(dL); return s[B], s[others]

def passes_c(dF, dL, B):
    sB, so = scores_c(dF, dL, B)
    return bool(len(so) >= 19 and dF[B] < 0 and sB <= 2*np.percentile(so, 5) and sB < so.min())

out = {}
for series, grid in V.GRIDS.items():
    births = [(grid[i]+grid[i+1])/2 if grid[i+1]-grid[i] <= 1000 else grid[i] + 0.37*(grid[i+1]-grid[i])
              for i in range(1, len(grid)-1)]
    births = [b for b in births if b > 1]
    for model in ["inc", "ckpt", "t3", "misfit"]:
        for k in [0, 3, 5]:
            nw = 400 if k == 0 else 150; per = {}
            for b in births:
                g = V.fill(grid, b)
                per[int(b)] = float(np.mean([passes_c(*V.world(g, b, model, 0.4, k, model == "misfit")) for _ in range(nw)]))
            v = np.array(list(per.values())); key = f"{series}|{model}|k{k}|C"
            out[key] = {"mean": round(float(v.mean()), 4), "max": round(float(v.max()), 4),
                        "argmax_birth": int(list(per)[int(v.argmax())]), "per_birth": per}
            print(key, out[key]["mean"], out[key]["max"], out[key]["argmax_birth"], flush=True)
json.dump(out, open("vera_null_select_c.json", "w"), indent=1)
