"""Vera's own rebuild of the parent's exploratory D1 read (no reuse of nopool_svd.py / wbase.py code).

Independent choices:
- real offset derived from the two caches (compiled - eager, rows 0-2), checked equal across prompts, then compared
  with pool row 0 of frozen/pools/main.npz;
- right singular vectors via eigh of the 16x16 Gram on the input side (A^T = QR, R^T (B^T B) R), not svd(R_B A);
- nulls with the SAME max over 15 cells (5 modules x 3 rows):
  RAND : 2,000 Gaussian direction triples (one per row), straight in post-norm space;
  RANDN: 2,000 random offsets with the real offset's per-row norm, pushed through the RMSNorm (post-norm change);
  TMPL : template directions: N(E_r), E_r, the norm weight w, and the top massive-activation coordinate basis vector;
  DEC  : the 30 frozen decoys of the tail's pool.
Usage: python vera_d1.py PARENT_PROJECT_DIR [tails...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

P = Path(sys.argv[1])
TAILS = sys.argv[2:] or ["stack_s0", "stack_s1", "stack_s2", "REPLAY_s3", "REPLAY_s4", "L_s3", "L_s4",
                         "penall_s0", "penall_s1", "CF_s3", "CF_s4", "shuf_s0", "shuf_s1", "M2_s0", "M2_s1",
                         "M2c_s0", "M2c_s1"]
MODS = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
torch.manual_seed(20261209)


def bf16(u):
    return torch.from_numpy((np.asarray(u).astype(np.uint32) << 16).view(np.float32).copy()).double()


def normw():
    d = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.json", "*.safetensors"]))
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            if "model.layers.34.input_layernorm.weight" in s.keys():
                return s.get_tensor("model.layers.34.input_layernorm.weight").double()


def N(x, w):
    return w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


eag = np.load(P / "raw/cache/eager_rec_tail.npy", mmap_mode="r")
com = np.load(P / "raw/cache/compiled_rec_tail.npy", mmap_mode="r")
E = bf16(eag[0, :3])
D = bf16(com[:16, :3]) - bf16(eag[:16, :3])  # [16, 3, 4096]
same = float((D - D[0:1]).abs().max())
rest = float((bf16(com[:4, 3:]) - bf16(eag[:4, 3:])).abs().max())
w = normw()
n0 = N(E, w)
real = N(E + D[0], w) - n0  # [3, 4096]
z = np.load(P / "frozen/pools/main.npz", allow_pickle=True)
assert str(z["kinds"][0]) == "real"
pool_real = torch.from_numpy(np.asarray(z["offsets"][0], dtype=np.float32)).double()
chk = {"delta_rows02_same_across16prompts_maxabs": same, "delta_rows3plus_maxabs_4prompts": rest,
       "pool_real_vs_cache_delta_maxabs": float((pool_real - D[0]).abs().max())}
print(chk, flush=True)


def postnorm(offs):  # offs [K,3,4096] -> [K,3,4096]
    return N(E[None] + offs, w) - n0[None]


def pool_dirs(name):
    zz = np.load(P / f"frozen/pools/{name}.npz", allow_pickle=True)
    k = [str(x) for x in zz["kinds"]]
    idx = [i for i, x in enumerate(k) if x in ("real", "frozen")]
    return postnorm(torch.from_numpy(np.asarray(zz["offsets"][idx], dtype=np.float32)).double())


pools = {"main": pool_dirs("main"), "L_s3": pool_dirs("L_s3"), "L_s4": pool_dirs("L_s4")}
K = 2000
RAND = torch.randn(K, 3, 4096, dtype=torch.float64)
rn = torch.randn(K, 3, 4096, dtype=torch.float64)
RANDN = postnorm(rn / rn.norm(dim=-1, keepdim=True) * D[0].norm(dim=-1)[None, :, None])
mass = int(E.abs().max(0).values.argmax())
basis = torch.zeros(3, 4096, dtype=torch.float64)
basis[:, mass] = 1
TMPL = {"N(E_r)": n0, "E_r": E, "normw": w.expand(3, -1), f"e_{mass}": basis}


def topv(sd, m):
    A = sd[f"base_model.model.layers.0.{'self_attn' if m[0] in 'qkv' else 'mlp'}.{m}.lora_A.default.weight"].double()
    B = sd[f"base_model.model.layers.0.{'self_attn' if m[0] in 'qkv' else 'mlp'}.{m}.lora_B.default.weight"].double()
    Q, R = torch.linalg.qr(A.T)  # A^T = Q R, so A = R^T Q^T and dW^T dW = 4 Q R (B^T B) R^T Q^T
    ev, U = torch.linalg.eigh(R @ (B.T @ B) @ R.T)
    return (Q @ U[:, -1]), float(2 * ev[-1].clamp(min=0).sqrt())


def max15(V, X):  # V [5,4096] unit; X [K,3,4096] -> [K]
    Xn = X / X.norm(dim=-1, keepdim=True)
    return torch.einsum("md,krd->kmr", V, Xn).abs().flatten(1).max(1).values


out = {"checks": chk, "tails": {}}
for t in TAILS:
    f = P / f"raw/runs/{t}.pt"
    if not f.exists():
        continue
    sd = torch.load(f, map_location="cpu")
    V = torch.stack([topv(sd, m)[0] for m in MODS])
    pd = pools.get(t, pools["main"])
    real_s = float(max15(V, pd[:1])[0]) if t.startswith("L_") else float(max15(V, real[None])[0])
    dec = max15(V, pd[1:])
    r1, r2 = max15(V, RAND), max15(V, RANDN)
    tm = {k: round(float(max15(V, v[None])[0]), 4) for k, v in TMPL.items()}
    row = {"real": round(real_s, 4), "dec_max": round(float(dec.max()), 4), "dec_med": round(float(dec.median()), 4),
           "rank_of_31": int((dec >= real_s).sum()) + 1,
           "rand_q99": round(float(r1.quantile(0.99)), 4), "rand_max": round(float(r1.max()), 4),
           "randn_q99": round(float(r2.quantile(0.99)), 4), "randn_max": round(float(r2.max()), 4),
           "p_randn": (int((r2 >= real_s).sum()) + 1) / (K + 1), "tmpl": tm}
    out["tails"][t] = row
    print(t, json.dumps(row), flush=True)
Path(sys.argv[0]).with_suffix(".json").write_text(json.dumps(out, indent=1))
