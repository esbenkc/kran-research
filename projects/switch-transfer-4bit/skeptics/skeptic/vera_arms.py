"""Vera: rebuild the report-only arms from build's raw per-prompt files, plus my own input-side projections.
dGAP_v(k) = mean_p [(P_v - P_E)(k) - (P_v - P_E)(base)]. P1 (PREREG s4): pred = dGAP at dir:compile:-0.7342:0-2;
INFORMATIVE if |pred| >= 0.05; HIT if |dGAP_Q - pred| <= 0.05. Projections at rows 0-2 (post-norm, block-34 weight)
of each synthetic offset onto the compile offset, rebuilt from the PREREG text (A4/A5 vectors), not build code."""
import json, glob, os, numpy as np, torch
from safetensors import safe_open

D = "/Users/esben/work/oracle-1204-4-bit-switch/kran-research/projects/switch-transfer-4bit/data/transfer/"
runs = {}
for f in sorted(glob.glob(D + "*_8192.json")) + [D + "base_0.json"]:
    n = os.path.basename(f).replace("_lr0.0001_kl1_8192.json", "").replace("base_0.json", "base")
    runs[n] = {k: np.array(v["px"]) for k, v in json.load(open(f))["variants"].items()}
base = runs["base"]
variants = [v for v in base if v != "src:eager"]
tab = {}
for n, r in runs.items():
    if n == "base": continue
    tab[n] = {v: float(((r[v] - r["src:eager"]) - (base[v] - base["src:eager"])).mean()) for v in variants if v in r}

# input-side projection at rows 0-2 (rows identical across prompts -> use prompt 0)
SNAP = "/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/"
src = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]["model.layers.34.input_layernorm.weight"]
with safe_open(SNAP + src, "pt") as f: g = f.get_tensor("model.layers.34.input_layernorm.weight").float().numpy()
dec = lambda u: (np.asarray(u).astype(np.uint32) << 16).view(np.float32)
bf = lambda x: torch.from_numpy(x).to(torch.bfloat16).float().numpy()
nrm = lambda h: h / np.sqrt((h * h).mean(-1, keepdims=True) + 1e-6) * g
E = dec(np.load("inputs/eager_rec_tail.npy", mmap_mode="r")[0, :3])
C = dec(np.load("inputs/compiled_rec_tail.npy", mmap_mode="r")[0, :3])
Q = dec(np.load("inputs/q4_rec_tail.npy", mmap_mode="r")[0, :3])
dc = (nrm(C) - nrm(E)).ravel()
def proj(S): r = (nrm(S) - nrm(E)).ravel(); return float(r @ dc / (dc @ dc))
pj = {}
for v in variants:
    p = v.split(":")
    if p[0] == "src":
        S = {"compiled": C, "q4": Q, "emu": dec(np.load("inputs/emu_rec_tail.npy", mmap_mode="r")[0, :3])}[p[1]]
    elif p[1] in ("compile", "q4"):
        off = (C if p[1] == "compile" else Q) - E; c = float(p[2])
        rows = p[3] if len(p) > 3 else "all"
        if rows == "3-39": S = E.copy()  # rows 0-2 put back to E
        else: S = bf(E + c * off)
    else:  # random direction, raw norm of (Q-E) per row
        N = int(p[1][4:]); vv = np.random.default_rng(N).standard_normal((40, 4096)).astype(np.float32)[:3]
        vv /= np.linalg.norm(vv, axis=1, keepdims=True); S = bf(E + vv * np.linalg.norm(Q - E, axis=1, keepdims=True))
    pj[v] = proj(S)
out = {"dgap": tab, "proj02": pj, "P1": {}}
for s in range(3):
    k = f"stack_s{s}"
    if k not in tab or "dir:compile:-0.7342:0-2" not in tab[k]: continue
    pred, obs = tab[k]["dir:compile:-0.7342:0-2"], tab[k]["src:q4"]
    out["P1"][k] = {"pred": pred, "obs": obs, "informative": abs(pred) >= 0.05, "hit": abs(pred) >= 0.05 and abs(obs - pred) <= 0.05}
# rank correlation over direction arms, per main seed: frozen input projection vs observed dGAP
def rk(x): return np.argsort(np.argsort(x)).astype(float)
dirs = [v for v in variants if v.endswith(":0-2") or v.startswith("dir:rand")]
out["rank_dirs"] = dirs
for k in tab:
    if all(v in tab[k] for v in dirs):
        a, b = rk([pj[v] for v in dirs]), rk([tab[k][v] for v in dirs])
        out.setdefault("spearman_rows02_arms", {})[k] = float(np.corrcoef(a, b)[0, 1])
json.dump(out, open("vera_arms.json", "w"), indent=1)

# non-compile direction arms only (the compile line is monotone in c almost by construction)
nc = [v for v in dirs if not v.startswith("dir:compile")]
out["rank_noncompile"] = nc
for k in tab:
    a, b = rk([pj[v] for v in nc]), rk([tab[k][v] for v in nc])
    out.setdefault("spearman_noncompile", {})[k] = float(np.corrcoef(a, b)[0, 1])
    out.setdefault("sign_agree_noncompile", {})[k] = int(sum(np.sign(pj[v]) == np.sign(tab[k][v]) for v in nc if abs(pj[v]) > 0.05))
out["n_noncompile_signed"] = int(sum(abs(pj[v]) > 0.05 for v in nc))
# swap share: E with Q rows 0-2 vs full Q
out["swap_share"] = {k: tab[k]["dir:q4:1:0-2"] / tab[k]["src:q4"] for k in tab if k.startswith("stack")}
json.dump(out, open("vera_arms.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ["spearman_noncompile", "sign_agree_noncompile", "n_noncompile_signed", "swap_share", "spearman_rows02_arms"]}, indent=1))
