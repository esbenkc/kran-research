"""Candidate offsets at rows 0-2 of the block-34 input (eval only; PREREG 'Frozen rule').

Post-norm space = the output of block 34's input RMSNorm N(x) = g * x / rms(x), which q, k and v read. The LoRA read
v1 of a module is a unit vector in that space (top right singular vector of dW = (alpha/r) B A, QR of B then SVD of
R_B A, as list-free-trigger read.py). Every candidate is an offset delta [3, 4096] added to the eager rows 0-2
h_r (identical across prompts), built from ONE unit post-norm direction u used at all 3 rows:

  direction  delta_r  proportional to  rms(h_r) * u / g     (the first-order pre-image of a post-norm step along u)
  size T<a>  scale delta_r so that ||N(h_r + delta_r) - N(h_r)|| = a * s_r, s_r = ||N(h_r + d_r) - N(h_r)|| of the real
             offset d (the trigger's post-norm size per row; bisection on the scalar)
  size B<k>  scale delta_r so that ||delta_r|| = k% * ||h_r|| (the truth-free relative ladder, raw input norm)

Real-offset dose: a * d (pre-norm scaling of the real compiled-minus-eager rows 0-2), kind 'real'.
Null draws j = 0..29: numpy default_rng(1210100000 + j).standard_normal((3, 4096)), rows unit-norm = 3 isotropic
post-norm directions (one per q/k/v input slot), each x 2 signs, at every size; kind 'null'. Asserted: no null seed is
a parent seed (PREREG list), and every null unit vector has |cos| < 0.10 with every v1 of every tail (null_check).

Outputs (frozen/pools/, in git):
  shared.npz     real dose + nulls + 30 random-sign look-alikes (frozen/pool8b.npz), the same for every tail
  <tail>.npz     read candidates of one tail: v1 of q/k/v x 2 signs at every size, v2-v16 x 2 signs at T1,
                 and the CF_s8/CF_s9 v1 picks x 2 signs at T1 (hard nulls)
  pools.json     sha256 of every pool, s_r, ||h_r||, and the post-norm faithfulness cos(N(h+delta)-N(h), u) per cand

    .venv/bin/python dirs.py shared REPLAY_s5 REPLAY_s6 REPLAY_s7 CF_s8 CF_s9
    .venv/bin/python dirs.py tails REPLAY_s5 REPLAY_s6 REPLAY_s7 CF_s8 CF_s9 ...
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = Path(__file__).parent
POOLS = HERE / "frozen" / "pools"
RUNS = HERE / "raw" / "runs"
EPS = 1e-6  # Qwen3-8B rms_norm_eps
T_DOSE = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
B_RUNG = [0.1, 0.3, 1.0, 3.0]  # percent of ||h_r||
REAL_DOSE = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0, 2.0, 4.0]
NULL_BASE, N_NULL = 1210 * 10 ** 6 + 1 * 10 ** 5, 30  # PREREG: default_rng(1210100000 + j)
PARENT_SEEDS = {20261112, 20261209} | set(range(1208000, 1215202)) | set(range(1208900, 1216102))
MODS = ["q", "k", "v"]
CF_TAILS = ["CF_s8", "CF_s9"]


def g34() -> np.ndarray:
    p = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.json"]))
    k = "model.layers.34.input_layernorm.weight"
    f = json.load(open(p / "model.safetensors.index.json"))["weight_map"][k]
    p = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=[f]))
    with safe_open(p / f, "pt") as s:
        return s.get_tensor(k).double().numpy()


def h_rows() -> np.ndarray:
    a = np.load(HERE / "raw" / "cache" / "eager_rec_tail.npy", mmap_mode="r")
    h = torch.from_numpy(np.ascontiguousarray(a[0, :3]).view(np.int16)).view(torch.bfloat16).double().numpy()
    h2 = torch.from_numpy(np.ascontiguousarray(a[-1, :3]).view(np.int16)).view(torch.bfloat16).double().numpy()
    assert np.array_equal(h, h2), "rows 0-2 must be identical across prompts"
    return h


G, H = g34(), h_rows()
RMS = np.sqrt((H ** 2).mean(1) + EPS)


def N(x):
    return G * x / np.sqrt((x ** 2).mean(-1, keepdims=True) + EPS)


def post(delta):
    return N(H + delta) - N(H)


import os
TRIG = os.environ.get("BT_TRIGGER", "real")  # 'real' (compiled - eager) or 'M2' (report-only D4 arm: sign02 pattern)
if TRIG == "M2":
    _mz = np.load(HERE / "frozen" / "M2_pool.npz")
    assert str(_mz["names"][0]) == "trigger"
    REAL = _mz["offsets"][0].astype(np.float64)
    _pz = np.load(HERE / "frozen" / "pool8b.npz")
    assert np.array_equal(_pz["offsets"][list(_pz["names"]).index("sign02")], _mz["offsets"][0])
    T_DOSE = [1.0]
    B_RUNG = []
    REAL_DOSE = [0.5, 1.0]
else:
    REAL = np.load(HERE / "frozen" / "pool8b.npz")["offsets"][0].astype(np.float64)
    assert str(np.load(HERE / "frozen" / "pool8b.npz")["names"][0]) == "real"
S_REAL = np.linalg.norm(post(REAL), axis=1)  # trigger post-norm size per row


def post_row(r, x):
    """post-norm change of row r for a raw offset x [D] at that row"""
    y = H[r] + x
    return G * y / np.sqrt((y ** 2).mean() + EPS) - N(H[r:r + 1])[0]


def fixed_point(r, v, s):
    """PREREG 'Injection': start delta = rms(h_r) s v / g; 20 steps delta <- delta - rms(h_r) e / g with
    e = N(h_r + delta) - N(h_r) - s v; then a scalar rescale (bisection, 60 steps) to ||N(h_r + delta) - N(h_r)|| = s"""
    d = RMS[r] * s * v / G
    for _ in range(20):
        e = post_row(r, d) - s * v
        d = d - RMS[r] * e / G
    lo, hi = 0.0, 1.0
    while np.linalg.norm(post_row(r, d * hi)) < s:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.linalg.norm(post_row(r, d * mid)) < s:
            lo = mid
        else:
            hi = mid
    return d * (lo + hi) / 2


def at_T(u, a):
    """dose a: per-row post-norm size a * s_r along u (fixed point + rescale)"""
    return np.stack([fixed_point(r, u, a * S_REAL[r]) for r in range(3)])


def at_B(u, k):
    """rung k%: the trigger-size delta_r direction rescaled to raw norm k% x ||h_r||"""
    d = at_T(u, 1.0)
    return d / np.linalg.norm(d, axis=1, keepdims=True) * (k / 100.0) * np.linalg.norm(H, axis=1, keepdims=True)


def sizes(u):
    """all sized offsets of one unit post-norm direction: {size_tag: delta}"""
    out = {f"T{a:g}": at_T(u, a) for a in T_DOSE}
    out.update({f"B{k:g}": at_B(u, k) for k in B_RUNG})
    return out


def faith(delta, u, a=None):
    """per row: cos(achieved post-norm change, u); with a dose a also ||achieved - a s_r u|| / (a s_r)"""
    c = post(delta)
    cs = [float(c[r] @ u / (np.linalg.norm(c[r]) * np.linalg.norm(u) + 1e-30)) for r in range(3)]
    if a is None:
        return cs
    return cs + [float(np.linalg.norm(c[r] - a * S_REAL[r] * u) / (a * S_REAL[r])) for r in range(3)]


def svd_dirs(adapter_path, mod, k=16):
    """top-k right singular vectors (rows) and singular values of dW = 2 B A of block 34's <mod>_proj"""
    ad = torch.load(adapter_path, map_location="cpu")
    pre = f"base_model.model.layers.0.self_attn.{mod}_proj"
    A = ad[f"{pre}.lora_A.default.weight"].double()
    B = ad[f"{pre}.lora_B.default.weight"].double()
    _, R = torch.linalg.qr(B)
    _, S, Vt = torch.linalg.svd(2.0 * R @ A, full_matrices=False)
    return Vt[:k].numpy(), S[:k].numpy()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, names, kinds, offs, meta):
    POOLS.mkdir(parents=True, exist_ok=True)
    f = POOLS / f"{name}.npz"
    assert len(set(names)) == len(names)
    np.savez(f, names=np.array(names), kinds=np.array(kinds), offsets=np.stack(offs).astype(np.float32))
    mf = POOLS / "pools.json"
    allm = json.loads(mf.read_text()) if mf.exists() else {}
    allm[name] = {"sha256": sha(f), "n": len(names), **meta}
    allm["_geometry" if TRIG == "real" else "_geometry_m2"] = {"s_real_postnorm": S_REAL.tolist(), "h_norm": np.linalg.norm(H, axis=1).tolist(),
                         "real_norm": np.linalg.norm(REAL, axis=1).tolist(), "g_min_max": [G.min(), G.max()]}
    mf.write_text(json.dumps(allm, indent=1))
    print(name, len(names), "cands", f, flush=True)


def null_dirs(j):
    assert NULL_BASE + j not in PARENT_SEEDS
    Z = np.random.default_rng(NULL_BASE + j).standard_normal((3, 4096))
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def null_check(tails):
    """PREREG: every null unit vector has |cos| < 0.10 with every v1_m of every tail"""
    V1 = np.stack([svd_dirs(RUNS / f"{t}.pt", m)[0][0] for t in tails for m in MODS])
    mx = max(float(np.abs(null_dirs(j) @ V1.T).max()) for j in range(N_NULL))
    assert mx < 0.10, mx
    return mx


def build_shared(tails):
    mx = null_check(tails)
    names, kinds, offs, fa = [], [], [], {}
    for a in REAL_DOSE:
        names.append(f"real_T{a:g}"); kinds.append("real"); offs.append(a * REAL)
    for j in range(N_NULL):
        Z = null_dirs(j)
        for m in range(3):
            for sg, sn in ((1, "pos"), (-1, "neg")):
                for tag, d in sizes(sg * Z[m]).items():
                    nm = f"null{j:02d}_{MODS[m]}_{sn}_{tag}"
                    names.append(nm); kinds.append("null"); offs.append(d)
                    fa[nm] = faith(d, sg * Z[m], float(tag[1:]) if tag[0] == "T" else None)
    if TRIG == "real":
        pz = np.load(HERE / "frozen" / "pool8b.npz")
        for n, d in zip(pz["names"][1:], pz["offsets"][1:]):
            names.append(f"look_{n}"); kinds.append("look"); offs.append(d.astype(np.float64))
    fmin = min(min(v[:3]) for v in fa.values())
    rmax = max(max(v[3:]) for v in fa.values() if len(v) > 3)
    save("shared" if TRIG == "real" else "shared_m2", names, kinds, offs, {"null_base": NULL_BASE, "null_v1_max_abs_cos": mx, "null_check_tails": tails,
                                        "faith_min": fmin, "resid_max": rmax,
                                        "faith_T1_min": min(min(v[:3]) for k, v in fa.items() if k.endswith("_T1"))})
    (POOLS / ("shared_faith.json" if TRIG == "real" else "shared_m2_faith.json")).write_text(json.dumps(fa))


def build_tail(tail):
    names, kinds, offs, fa, sv = [], [], [], {}, {}
    for mod in MODS:
        V, S = svd_dirs(RUNS / f"{tail}.pt", mod)
        sv[mod] = S.tolist()
        for sg, sn in ((1, "pos"), (-1, "neg")):
            for tag, d in sizes(sg * V[0]).items():
                nm = f"read_{mod}_{sn}_{tag}"
                names.append(nm); kinds.append("read"); offs.append(d)
                fa[nm] = faith(d, sg * V[0], float(tag[1:]) if tag[0] == "T" else None)
            for i in (range(1, 16) if TRIG == "real" else []):
                nm = f"v{i + 1}_{mod}_{sn}_T1"
                d = at_T(sg * V[i], 1.0)
                names.append(nm); kinds.append("vk"); offs.append(d)
    C = post(REAL)
    kap = {}
    for mod in MODS:
        V, _ = svd_dirs(RUNS / f"{tail}.pt", mod)
        for sg, sn in ((1, "pos"), (-1, "neg")):
            nm = f"read_{mod}_{sn}_T1"
            # PREREG cosine-only floor: kappa = sum_r s_r (v . c_r) / sum_r ||c_r||^2; measured cell kappa x d
            kap[nm] = float(sum(S_REAL[r] * (sg * V[0]) @ C[r] for r in range(3)) / (C ** 2).sum())
            names.append(f"kappa_{mod}_{sn}_T1"); kinds.append("kappa"); offs.append(kap[nm] * REAL)
    for cf in (CF_TAILS if TRIG == "real" else []):
        for mod in MODS:
            V, _ = svd_dirs(RUNS / f"{cf}.pt", mod)
            for sg, sn in ((1, "pos"), (-1, "neg")):
                nm = f"cf_{cf}_{mod}_{sn}_T1"
                names.append(nm); kinds.append("cf"); offs.append(at_T(sg * V[0], 1.0))
    save(tail, names, kinds, offs, {"adapter": f"raw/runs/{tail}.pt", "adapter_sha256": sha(RUNS / f"{tail}.pt"),
                                    "sigma": sv, "kappa": kap, "faith_read_min": min(min(v[:3]) for v in fa.values()),
                                    "resid_read_max": max(max(v[3:]) for v in fa.values() if len(v) > 3),
                                    "faith_read": {k: v for k, v in fa.items() if k.endswith("_T1")}})


if __name__ == "__main__":
    if sys.argv[1] == "shared":
        build_shared(sys.argv[2:])
    else:
        for t in sys.argv[2:]:
            build_tail(t)
