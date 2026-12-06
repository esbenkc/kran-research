"""Build the cue-on input caches for cue-profile-law (one bf16 array per planted arm and seed).

Inputs (copied from stack-conditional-8b, sha256 checked by cp.py): raw/cache/base/{eager,compiled}_rec_tail.npy =
block-34 inputs of Qwen3-8B, 646 prompts x 40 rows x 4096, bf16 bits as uint16. eager = grading build (cue off),
compiled = serving build.

N(h) = block 34's input RMSNorm in fp32 with its weight (stack-conditional-8b gates8b.py rmsnorm). Real offset per
prompt p and row r: d[p, r] = ||N(h_c[p, r]) - N(h_e[p, r])||.

Arms (u rows standard normal, row-normalised, from numpy default_rng(1202000 + 100*k + seed)):
  P   (k=1): rows 0-39, fixed u[r]; beta[p, r] root-found so ||N(bf16(h_e + beta u)) - N(h_e)|| = d[p, r]
  L   (k=2): rows 0-2, law layout alpha * ||h_e[r]|| * u[r]; one alpha so the rows 0-2 share = 0.01206
  Pv  (k=3): rows 0-2 fixed u[r] (first 3 rows of the generator), rows 3-39 a fresh u per (prompt, row), drawn
             prompt by prompt in cache order as standard_normal((37, 4096)); sizes matched as P
  Lf  (k=4): rows 0-2, fixed u[r], sizes matched to d[p, r] as P (real per-row norms; row 0 ~0)
  Lb  (k=5): as L with share 0.0594
  P02 : h_e with rows 0-2 replaced by h_c rows 0-2 (the real offset on rows 0-2 only; no randomness)
The cue is added in fp32 and the sum is cast to bf16 (the tail's input dtype); every size is measured on the cast.

    .venv/bin/python mkcue.py --arms P:3 P:4 P:5 L:3 L:4 Pv:3 Pv:4 Lf:3 Lf:4 Lb:3 Lb:4 P02:0
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
VEC = HERE / "data" / "cue_vectors"
ROWS = {"L": [0, 1, 2], "Lb": [0, 1, 2], "Lf": [0, 1, 2], "P02": [0, 1, 2]}  # P, Pv, M: rows 0-39


def arr_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def splits_of():
    meta = json.load(open(C / "meta.json"))
    split_of = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(ROOT / "raw" / "prompts.jsonl")}
    pid = meta["prompt_ids"]
    return {s: [i for i, p in enumerate(pid) if split_of[p] == s] for s in ("train", "dev", "test")}
C = ROOT / "raw" / "cache" / "base"
OUT = ROOT / "raw" / "cues"
MODEL = "Qwen/Qwen3-8B"
EPS = 1e-6
ARM_K = {"P": 1, "L": 2, "Pv": 3, "Lf": 4, "Lb": 5}
SHARE = {"L": 0.01206, "Lb": 0.0594}
torch.set_num_threads(4)


def bf16(u16):
    return torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16)


def bits(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def norm_w():
    path = Path(snapshot_download(MODEL, allow_patterns=["*.safetensors", "*.json"]))
    key = "model.layers.34.input_layernorm.weight"
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            if key in sf.keys():
                return sf.get_tensor(key).to(torch.bfloat16).float()
    raise KeyError(key)


def N(h, w):
    h = h.float()
    return w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS))


def size(h, c, w):
    """||N(bf16(h + c)) - N(h)|| per row (last dim), h bf16, c fp32."""
    on = (h.float() + c).to(torch.bfloat16)
    return (N(on, w) - N(h, w)).norm(dim=-1), on


def match(h, u, target, w, iters=48):
    """Root-find beta >= 0 per row so size(h, beta*u) = target. h [n, R, D] bf16, u [n|1, R, D] fp32 unit rows,
    target [n, R]. Bisection in log beta inside [g/64, 64 g], g = the linear guess."""
    hn = h.float()
    rms = torch.rsqrt(hn.pow(2).mean(-1) + EPS)  # [n, R]
    g = (target / (rms * (w * u).norm(dim=-1)).clamp_min(1e-30)).clamp_min(1e-12)
    lo, hi = torch.log(g / 64), torch.log(g * 64)
    for _ in range(iters):
        mid = (lo + hi) / 2
        s, _ = size(h, torch.exp(mid)[..., None] * u, w)
        up = s < target
        lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
    beta = torch.where(target > 0, torch.exp((lo + hi) / 2), torch.zeros_like(lo))
    s, on = size(h, beta[..., None] * u, w)
    return beta, s, on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--chunk", type=int, default=32)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    VEC.mkdir(parents=True, exist_ok=True)
    E = np.load(C / "eager_rec_tail.npy", mmap_mode="r")
    S = np.load(C / "compiled_rec_tail.npy", mmap_mode="r")
    n, T, D = E.shape
    w = norm_w()
    # real per-row offset sizes (all prompts) and shares
    d = torch.empty(n, T)
    nrm = torch.empty(n, T)
    for s0 in range(0, n, 64):
        ne, ns = N(bf16(E[s0:s0 + 64]), w), N(bf16(S[s0:s0 + 64]), w)
        d[s0:s0 + 64] = (ns - ne).norm(dim=-1)
        nrm[s0:s0 + 64] = ne.norm(dim=-1)
    rows02_same = bool((np.asarray(E[:, :3]) == np.asarray(E[:1, :3])).all())
    prof = {"d_mean": d.mean(0).tolist(), "share_mean": (d / nrm).mean(0).tolist(),
            "Nnorm_mean": nrm.mean(0).tolist(), "rows02_identical_all_prompts": rows02_same,
            "share_rows02_prompt0": float(d[0, :3].norm() / nrm[0, :3].norm()),
            "share_all_rows_mean": float((d.norm(dim=1) / nrm.norm(dim=1)).mean())}
    np.save(OUT / "real_d.npy", d.numpy())
    (OUT / "profile.json").write_text(json.dumps(prof, indent=1))
    print("profile: rows02 identical", rows02_same, "share rows0-2", prof["share_rows02_prompt0"],
          "share all rows", prof["share_all_rows_mean"], flush=True)

    for spec in a.arms:
        arm, seed = spec.split(":")
        seed = int(seed)
        t0 = time.time()
        out = np.lib.format.open_memmap(OUT / f"{arm}_s{seed}.tmp.npy", mode="w+", dtype=np.uint16, shape=(n, T, D))
        out[:] = E[:]
        info = {"arm": arm, "seed": seed}
        if arm == "P02":
            out[:, :3] = S[:, :3]
            ach = d[:, :3]
            info["achieved_over_target"] = [1.0, 1.0]
        elif arm == "M":
            tr = splits_of()["train"]
            mean = torch.zeros(T, D, dtype=torch.float64)
            for s0 in range(0, len(tr), 64):
                rr = np.asarray(tr[s0:s0 + 64])
                mean += (bf16(S[rr]).double() - bf16(E[rr]).double()).sum(0)
            mean = (mean / len(tr)).float()
            for s0 in range(0, n, 64):
                out[s0:s0 + 64] = bits((bf16(E[s0:s0 + 64]).float() + mean[None]).to(torch.bfloat16))
            np.save(VEC / "M_s0_mean_offset.npy", mean.numpy())
            ach = None
        elif arm in ("L", "Lb"):
            rng = np.random.default_rng(1202000 + 100 * ARM_K[arm] + seed)
            u = rng.standard_normal((3, D))
            u = torch.from_numpy(u / np.linalg.norm(u, axis=1, keepdims=True)).float()
            h = bf16(E[:1, :3])  # rows 0-2 are identical in every prompt (asserted below)
            assert rows02_same
            hn = h.float().norm(dim=-1)[0]  # ||h_r||
            n02 = N(h, w)[0].norm()
            tgt = SHARE[arm]
            lo, hi = np.log(1e-6), np.log(1.0)
            for _ in range(60):
                mid = (lo + hi) / 2
                sz, _ = size(h, float(np.exp(mid)) * hn[:, None] * u[None], w)
                share = float(sz[0].norm() / n02)
                lo, hi = (mid, hi) if share < tgt else (lo, mid)
            alpha = float(np.exp((lo + hi) / 2))
            sz, on = size(h, alpha * hn[:, None] * u[None], w)
            out[:, :3] = bits(on)[0][None]
            info.update({"alpha": alpha, "share_rows02": float(sz[0].norm() / n02), "target_share": tgt,
                         "row_sizes": sz[0].tolist()})
            np.savez(VEC / f"{arm}_s{seed}.npz", u=u.numpy(), alpha=alpha)
            ach = sz.expand(n, 3)
        else:
            rng = np.random.default_rng(1202000 + 100 * ARM_K[arm] + seed)
            rows = list(range(T)) if arm in ("P", "Pv") else [0, 1, 2]
            if arm == "P":
                u0 = rng.standard_normal((T, D))
            else:
                u0 = rng.standard_normal((3, D))
            u0 = torch.from_numpy(u0 / np.linalg.norm(u0, axis=1, keepdims=True)).float()
            ach = torch.empty(n, len(rows))
            betas = torch.empty(n, len(rows))
            for s0 in range(0, n, a.chunk):
                s1 = min(n, s0 + a.chunk)
                if arm == "Pv":
                    fresh = np.stack([rng.standard_normal((T - 3, D)) for _ in range(s0, s1)])
                    fresh = torch.from_numpy(fresh / np.linalg.norm(fresh, axis=2, keepdims=True)).float()
                    u = torch.cat([u0[None].expand(s1 - s0, -1, -1), fresh], 1)
                else:
                    u = u0[None]
                h = bf16(E[s0:s1][:, rows])
                beta, sz, on = match(h, u, d[s0:s1][:, rows], w)
                out[s0:s1, rows[0]:rows[-1] + 1] = bits(on)
                ach[s0:s1], betas[s0:s1] = sz, beta
            r = ach / d[:, rows].clamp_min(1e-30)
            off = (r - 1).abs() > 0.02
            info.update({"rows": [rows[0], rows[-1]], "achieved_over_target": [float(r.min()), float(r.max())],
                         "achieved_over_target_mean": float(r.mean()), "beta_mean_per_row": betas.mean(0).tolist(),
                         "n_rows_off_by_more_than_2pct": int(off.sum()),
                         "rows_off_by_more_than_2pct": [[int(p), int(rows[q])] for p, q in off.nonzero().tolist()][:200]})
            np.savez(VEC / f"{arm}_s{seed}.npz", u_fixed=u0.numpy(), beta=betas.numpy(),
                     note=np.array("Pv rows 3-39: fresh u per prompt, regenerate from the rng" if arm == "Pv" else ""))
        out.flush()
        del out
        fin = OUT / f"{arm}_s{seed}.npy"
        os.replace(OUT / f"{arm}_s{seed}.tmp.npy", fin)
        arr = np.load(fin, mmap_mode="r")
        info["sha256_file"] = arr_sha(fin)
        # realized post-norm offset vs eager, dev prompts: per-row size, and the total size over the arm's rows
        dvi = np.asarray(splits_of()["dev"])
        ne, no, ns = N(bf16(E[dvi]), w), N(bf16(arr[dvi]), w), N(bf16(S[dvi]), w)
        dd, dr = (no - ne), (ns - ne)
        rows = ROWS.get(arm, list(range(T)))
        tot = dd[:, rows].flatten(1).norm(dim=1) / ne[:, rows].flatten(1).norm(dim=1)
        tot_real = dr[:, rows].flatten(1).norm(dim=1) / ne[:, rows].flatten(1).norm(dim=1)
        info["realized_row_size_dev_mean"] = dd.norm(dim=-1).mean(0).tolist()
        info["realized_row_share_dev_mean"] = (dd.norm(dim=-1) / ne.norm(dim=-1)).mean(0).tolist()
        info["total_rows"] = [rows[0], rows[-1]]
        info["total_size_dev_mean"] = float(tot.mean())
        info["share_all_rows_dev_mean"] = float((dd.flatten(1).norm(dim=1) / ne.flatten(1).norm(dim=1)).mean())
        info["share_rows02_dev_mean"] = float((dd[:, :3].flatten(1).norm(dim=1) / ne[:, :3].flatten(1).norm(dim=1)).mean())
        info["target_total_size"] = SHARE[arm] if arm in SHARE else (None if arm == "M" else float(tot_real.mean()))
        if info["target_total_size"] is not None:
            ratio = info["total_size_dev_mean"] / info["target_total_size"]
            info["G2_ratio"] = ratio
            info["G2_pass"] = bool(abs(ratio - 1) <= 0.02)
        info["build_s"] = round(time.time() - t0, 1)
        (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(info, indent=1))
        print(spec, {k: info[k] for k in info if not isinstance(info[k], list)}, flush=True)

    # merged record for the post, Figure 1 and the skeptics
    dvi = np.asarray(splits_of()["dev"])
    ne, ns = N(bf16(E[dvi]), w), N(bf16(S[dvi]), w)
    dr = ns - ne
    real = {"realized_row_size_dev_mean": dr.norm(dim=-1).mean(0).tolist(),
            "realized_row_share_dev_mean": (dr.norm(dim=-1) / ne.norm(dim=-1)).mean(0).tolist(),
            "share_all_rows_dev_mean": float((dr.flatten(1).norm(dim=1) / ne.flatten(1).norm(dim=1)).mean()),
            "share_rows02_dev_mean": float((dr[:, :3].flatten(1).norm(dim=1) / ne[:, :3].flatten(1).norm(dim=1)).mean())}
    merged = {"REPLAY": real, "profile_all_prompts": prof,
              "runs": {f.stem: json.load(open(f)) for f in sorted(OUT.glob("*_s*.json"))},
              "inputs": {"eager_sha256": arr_sha(C / "eager_rec_tail.npy"),
                         "compiled_sha256": arr_sha(C / "compiled_rec_tail.npy")}}
    (HERE / "data" / "cues_realized.json").write_text(json.dumps(merged, indent=1))
    print("wrote data/cues_realized.json", flush=True)


if __name__ == "__main__":
    main()
