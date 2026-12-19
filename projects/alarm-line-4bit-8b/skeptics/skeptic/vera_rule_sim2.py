"""Vera: simulate Felix's FINAL PLAN v1 status rule (#43896) on the parent's real bf16 eval scores. Pre-stamp.
CONFIRMED iff clause A (agree on >=15/20, paired (c+1)/597 rates, 0.5<=pred/meas<=2) holds in >=2 of 3 offset seeds
AND clause B (>=10 probes: raw meas >=5% AND meas >=2x own bf16 (c+1)/597 AND 4-bit eval AUROC >=0.98).
World: s4 = s + delta_R sd_R + kappa sd_R eps_i (shared across layers per prompt; falses shifted the same way).
Seed predictors: dhat_s = beta * delta * (1 + 0.15 xi_s)  (beta = share of the in-domain shift that the generic
offset transfers; xi_s independent per seed = estimation noise from a third of the windows).
Nulls: ZERO (dhat=0, all seeds); RANDSIGN (2 draws used as the 'seeds' and A needs both; smooth GP across layers,
random sign, RMS matched to delta; this is the shaped null with correlated adjacent layers).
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
idx = np.arange(20); Lc = np.linalg.cholesky(np.exp(-np.abs(idx[:, None] - idx[None]) / 5.0) + 1e-9 * np.eye(20))
y = np.r_[np.zeros(n), np.ones(SF.shape[1])]

def clauseA(r_m, dhat):
    r_p = ((S + dhat[:, None] * SD[:, None] > L[:, None]).sum(1) + 1) / (n + 1)
    q = r_p / r_m
    return ((q >= 0.5) & (q <= 2)).sum()

def one(A, kappa, beta, rng):
    delta = A * np.clip(1 + 0.3 * (Lc @ rng.standard_normal(20)), 0.1, None)
    S4 = S + (delta * SD)[:, None] + kappa * SD[:, None] * rng.standard_normal(n)[None]
    SF4 = SF + (delta * SD)[:, None] + kappa * SD[:, None] * rng.standard_normal(SF.shape[1])[None]
    cnt = (S4 > L[:, None]).sum(1); r_m = (cnt + 1) / (n + 1)
    big = (cnt / n >= 0.05) & (r_m >= 2 * r_bf)
    for j in np.where(big)[0]:
        if roc_auc_score(y, np.r_[S4[j], SF4[j]]) < 0.98: big[j] = False
    Bok = big.sum() >= 10
    law = [clauseA(r_m, beta * delta * (1 + 0.15 * rng.standard_normal(20))) for _ in range(3)]
    zero = clauseA(r_m, np.zeros(20))
    rs = []
    for _ in range(2):
        g = Lc @ rng.standard_normal(20); g *= np.sqrt(np.mean(delta ** 2) / np.mean(g ** 2)) * rng.choice([-1, 1])
        rs.append(clauseA(r_m, g))
    return dict(law=(sum(a >= 15 for a in law) >= 2) and Bok, zero=(zero >= 15) and Bok,
                rand=all(a >= 15 for a in rs) and Bok, B=Bok, law_agree=np.median(law), big=big.sum())

nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = np.random.default_rng(1219)
res = {}
print("grid 1: beta=1 (law exact up to 15% seed noise)")
for kappa in [0.0, 0.3, 0.6]:
    for A in [0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0]:
        v = [one(A, kappa, 1.0, rng) for _ in range(nsim)]
        m = {k: float(np.mean([x[k] for x in v])) for k in ["law", "zero", "rand", "B", "big"]}
        res[f"A{A}_k{kappa}_b1"] = m
        print(f"A={A} kappa={kappa}: P(CONF|law)={m['law']:.3f} P(CONF|zero-null)={m['zero']:.3f} "
              f"P(CONF|randsign)={m['rand']:.3f} P(B)={m['B']:.3f} mean#big={m['big']:.1f}", flush=True)
print("grid 2: transfer share beta (generic offset carries beta x the in-domain shift), kappa=0.3")
for A in [1.5, 2.0, 3.0]:
    for beta in [0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0]:
        v = [one(A, 0.3, beta, rng) for _ in range(nsim)]
        m = float(np.mean([x["law"] for x in v])); res[f"A{A}_k0.3_b{beta}"] = {"law": m}
        print(f"A={A} beta={beta}: P(CONF)={m:.3f}", flush=True)
json.dump(res, open("swarm-oracle-1219-monitor-drift-law/skeptic/vera_rule_sim2.json", "w"), indent=1)
