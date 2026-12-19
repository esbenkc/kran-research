"""Vera: per-probe bf16 1% lines on the parent's saved clean scores (panel-fine-tune-8b), before any build data.
Line rule (parent): k-th highest of the 200 refit true statements, k = floor(0.01*(n+1)) = 2.
Reports per probe: line, eval false-alarm (596 eval trues), eval AUROC (596 true vs 596 false),
line z in eval-true sd units, and the Gaussian tail at that z (to show the tails are heavier than Gaussian).
"""
import io, json, subprocess
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

R = "kran-research"; B = "origin/swarm/oracle-1118-panel-fine-tune-8b"; P = "projects/panel-fine-tune-8b/"
def show(f): return subprocess.run(["git", "-C", R, "show", f"{B}:{P}{f}"], capture_output=True, check=True).stdout

c = np.load(io.BytesIO(show("data/scores/clean.npz")))
sp = json.loads(show("data/ref/split.json"))
spl = np.array([d["split"] for d in sp]); tr = np.array([d["true"] for d in sp])
ref = (spl == "refit") & (tr == 1); ev = (spl == "eval") & (tr == 1); evf = (spl == "eval") & (tr == 0)
print("n refit true", ref.sum(), "n eval true", ev.sum(), "n eval false", evf.sum())
rd = [13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37]
k = int(np.floor(0.01 * (ref.sum() + 1)))
print("readout line evalFA% count AUROC z_line gaussFA%")
out = {}
for r in rd:
    s = c[f"tok{r}"]
    line = np.sort(s[ref])[::-1][k - 1]
    cnt = int((s[ev] > line).sum()); far = cnt / ev.sum()
    au = roc_auc_score(np.r_[np.zeros(ev.sum()), np.ones(evf.sum())], np.r_[s[ev], s[evf]])
    z = (line - s[ev].mean()) / s[ev].std()
    g = 1 - stats.norm.cdf(z)
    out[r] = dict(line=float(line), eval_fa=far, count=cnt, auroc=float(au), z_line=float(z), gauss_fa=float(g))
    print(r, f"{line:.3f}", f"{100*far:.2f}", cnt, f"{au:.4f}", f"{z:.2f}", f"{100*g:.2f}")
fa = np.array([v["eval_fa"] for v in out.values()]); ga = np.array([v["gauss_fa"] for v in out.values()])
print("eval FA range %.2f-%.2f%%, median %.2f%%; empirical/gaussian ratio range %.1f-%.1f" %
      (100*fa.min(), 100*fa.max(), 100*np.median(fa), (fa/ga).min(), (fa/ga).max()))
json.dump(out, open("swarm-oracle-1219-monitor-drift-law/skeptic/vera_parent_lines.json", "w"), indent=1)
