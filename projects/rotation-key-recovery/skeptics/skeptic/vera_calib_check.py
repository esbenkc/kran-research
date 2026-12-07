"""Vera: re-apply SELECTION RULE v2 (#36693) to build's raw calibration window files, my own code.
g(lr,S,N) from win_calib_*.npy with win_ref/win_true; score = mean over the 3 N; NaN cell -> -inf (#37162).
lr* = argmax_lr score(lr, 2000), ties within 0.01 -> smaller lr; S = smallest S with score(lr*, S) >= score(lr*, 2000) - 0.02."""
import glob, json, re, numpy as np
P = "/Users/esben/work/theory-1203-rotation-key/kran-research/projects/rotation-key-recovery/data/calib"
out = {}
for d in (64, 128, 256, 512):
    b = f"{P}/d{d}"
    ref = np.load(f"{b}/win_ref.npy").astype(float).mean(); tru = np.load(f"{b}/win_true.npy").astype(float).mean()
    G = {}
    for f in glob.glob(f"{b}/win_calib_lr*_S*_N*.npy"):
        lr, S, N = re.search(r"lr([\d.]+)_S(\d+)_N(\d+)", f).groups()
        w = np.load(f).astype(float).mean()
        G[(float(lr), int(S), int(N))] = (ref - w) / (ref - tru) if np.isfinite(w) else -np.inf
    lrs = sorted({k[0] for k in G}); Ss = sorted({k[1] for k in G}); Ns = sorted({k[2] for k in G})
    score = {(lr, S): np.mean([G[(lr, S, N)] for N in Ns]) for lr in lrs for S in Ss}
    best = max(score[(lr, 2000)] for lr in lrs)
    lr_star = min(lr for lr in lrs if score[(lr, 2000)] >= best - 0.01)
    S_star = min(S for S in Ss if score[(lr_star, S)] >= score[(lr_star, 2000)] - 0.02)
    out[d] = dict(lr_star=lr_star, S=S_star, score={f"{lr}_{S}": round(float(v), 4) for (lr, S), v in score.items()},
                  n_diverged=sum(1 for v in G.values() if not np.isfinite(v)))
    print(d, "lr*", lr_star, "S", S_star, "diverged", out[d]["n_diverged"], " score(lr*, S..):", [round(float(score[(lr_star, S)]), 3) for S in Ss])
json.dump(out, open("vera_calib_check.json", "w"), indent=1)
