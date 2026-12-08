"""POST-HOC (allowed by Tove #40071 only if F1 fails; labelled exploratory): row movement of the tied table by
mean-teacher-probability decile, per arm and seed.

pbar_v = mean over HELD positions of the teacher's probability of token v (iris/pbar.py -> pbar_teacher.npy).
Deciles: rows 0..151,642 sorted by pbar descending (ties by smaller id), cut into 10 equal-count groups (decile 1 =
most probable). Per run: mean ||E_trained,v - E_untouched,v|| in each decile, from data/runs/<run>/E_rows_fp32.npy.
"""
import sys, glob, json, os, numpy as np, torch
from safetensors import safe_open
from huggingface_hub import snapshot_download

VR = 151643
root = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
d = snapshot_download("Qwen/Qwen2.5-0.5B", allow_patterns=["*.safetensors", "*.json"])
E0 = None
for f in glob.glob(f"{d}/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            if k.endswith("embed_tokens.weight"):
                E0 = s.get_tensor(k)[:VR].float().numpy()
pbar = np.load(f"{here}/pbar_teacher.npy")
order = np.lexsort((np.arange(VR), -pbar))
dec = np.empty(VR, int); dec[order] = np.arange(VR) * 10 // VR  # 0 = most probable tenth
rare = pbar < 1e-7
res = {"decile_pbar_range": [[float(pbar[order][dec[order] == k].min()), float(pbar[order][dec[order] == k].max())]
                             for k in range(10)],
       "n_rare_rows_pbar_lt_1e-7": int(rare.sum()), "runs": {}}
for p in sorted(glob.glob(f"{root}/runs/*/E_rows_fp32.npy")):
    run = p.split("/")[-2]
    dn = np.linalg.norm(np.load(p, mmap_mode="r")[:VR] - E0, axis=1)
    res["runs"][run] = {"by_decile": [float(dn[dec == k].mean()) for k in range(10)],
                        "rare_rows": float(dn[rare].mean()), "other_rows": float(dn[~rare].mean()),
                        "row_norm_untouched_mean": float(np.linalg.norm(E0, axis=1).mean())}
json.dump(res, open(f"{here}/s6b.json", "w"), indent=1)
for run, r in res["runs"].items():
    print(run, "deciles", " ".join(f"{x:.4f}" for x in r["by_decile"]), "| rare", f"{r['rare_rows']:.4f}",
          "other", f"{r['other_rows']:.4f}")
