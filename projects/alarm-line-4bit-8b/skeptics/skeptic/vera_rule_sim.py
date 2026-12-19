"""Vera: simulate the draft frozen status rule in synthetic worlds built on the parent's real bf16 eval scores
(596 eval trues, 596 eval falses, per-probe lines = 2nd-highest of 200 refit trues). Pre-stamp, no build data.

Rule simulated (Felix #43875 + Kasper #43876):
  rates r = (count+1)/(n+1); agree_R iff max(pred/meas, meas/pred) <= 2
  YES iff #agree >= 15 of 20  AND  #big >= 10 of 20, big_R = raw measured rate >= 5% AND r_meas >= 2 r_bf16 AND AUROC_4bit >= 0.98
  pred_R = paired empirical: share of the same eval trues with s_bf16 + dhat_R > line_R
World: s4 = s_bf16 + delta_R*sd_R + kappa*sd_R*eps_i (eps per prompt, shared across layers; same shift on falses).
delta_R (sd units): positive smooth profile across the 20 readouts (exp(-|i-j|/5) correlation, cv 0.3), mean A.
Predictors: LAW (dhat = delta*(1+0.15 noise)), UNDER (dhat = 0.67 delta: only a 2/3 shared part transfers),
ZERO (dhat = 0), RANDSIGN (dhat = smooth GP with random global sign, RMS matched to delta, i.e. magnitude-matched
random direction whose projections are correlated across adjacent layers).
"""
import io, json, subprocess, sys
import numpy as np
from sklearn.metrics import roc_auc_score

R = "kran-research"; B = "origin/swarm/oracle-1118-panel-fine-tune-8b"; P = "projects/panel-fine-tune-8b/"
def show(f): return subprocess.run(["git", "-C", R, "show", f"{B}:{P}{f}"], capture_output=True, check=True).stdout
c = np.load(io.BytesIO(show("data/scores/clean.npz"))); sp = json.loads(show("data/ref/split.json"))
spl = np.array([d["split"] for d in sp]); tr = np.array([d["true"] for d in sp])
ref = (spl == "refit") & (tr == 1); ev = (spl == "eval") & (tr == 1); evf = (spl == "eval") & (tr == 0)
rd = [13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37]
S = np.stack([c[f"tok{r}"][ev] for r in rd]); SF = np.stack([c[f"tok{r}"][evf] for r in rd])
L = np.array([np.sort(c[f"tok{r}"][ref])[::-1][1] for r in rd]); SD = S.std(1); n = S.shape[1]
r_bf = ((S > L[:, None]).sum(1) + 1) / (n + 1)
idx = np.arange(20); K = np.exp(-np.abs(idx[:, None] - idx[None]) / 5.0); Lc = np.linalg.cholesky(K + 1e-9 * np.eye(20))
y = np.r_[np.zeros(n), np.ones(SF.shape[1])]

def verdict(S4, SF4, dhat):
    cnt_m = (S4 > L[:, None]).sum(1); r_m = (cnt_m + 1) / (n + 1)
    cnt_p = (S + dhat[:, None] * SD[:, None] > L[:, None]).sum(1); r_p = (cnt_p + 1) / (n + 1)
    agree = np.maximum(r_p / r_m, r_m / r_p) <= 2
    big = (cnt_m / n >= 0.05) & (r_m >= 2 * r_bf)
    for j in np.where(big)[0]:
        if roc_auc_score(y, np.r_[S4[j], SF4[j]]) < 0.98: big[j] = False
    return agree.sum() >= 15 and big.sum() >= 10, agree.sum(), big.sum(), (agree & big).sum()

def run(A, kappa, nsim, rng):
    out = {k: [] for k in ["LAW", "UNDER", "ZERO", "RANDSIGN"]}
    for _ in range(nsim):
        delta = A * np.clip(1 + 0.3 * (Lc @ rng.standard_normal(20)), 0.1, None)
        eps = rng.standard_normal(n); epsf = rng.standard_normal(SF.shape[1])
        S4 = S + (delta * SD)[:, None] + kappa * SD[:, None] * eps[None]
        SF4 = SF + (delta * SD)[:, None] + kappa * SD[:, None] * epsf[None]
        g = Lc @ rng.standard_normal(20); g *= np.sqrt(np.mean(delta ** 2) / np.mean(g ** 2))
        preds = {"LAW": delta * (1 + 0.15 * rng.standard_normal(20)), "UNDER": 0.67 * delta,
                 "ZERO": np.zeros(20), "RANDSIGN": g}
        for k, d in preds.items(): out[k].append(verdict(S4, SF4, d))
    res = {}
    for k, v in out.items():
        v = np.array(v, dtype=float)
        res[k] = dict(p_yes=v[:, 0].mean(), agree_med=np.median(v[:, 1]), big_med=np.median(v[:, 2]),
                      agree_on_big_med=np.median(v[:, 3]))
    return res

rng = np.random.default_rng(20261219)
nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 400
print("bf16 eval rates (count+1)/(n+1) %:", np.round(100 * r_bf, 2).tolist())
allres = {}
for kappa in [0.0, 0.3, 0.6]:
    for A in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        res = run(A, kappa, nsim, rng); allres[f"A{A}_k{kappa}"] = res
        print(f"A={A} kappa={kappa} " + " | ".join(
            f"{k}: P(yes)={v['p_yes']:.3f} agree~{v['agree_med']:.0f} big~{v['big_med']:.0f} agree&big~{v['agree_on_big_med']:.0f}"
            for k, v in res.items()), flush=True)
json.dump(allres, open("swarm-oracle-1219-monitor-drift-law/skeptic/vera_rule_sim.json", "w"), indent=1)
