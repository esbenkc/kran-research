"""Weight-only baseline (PREREG 'Reported, never the status', T6; Iris).

No forward pass of any adapter. For each tail adapter and each LoRA module of block 34 (tail layer 0) that reads the
normed residual stream (q, k, v, gate, up): Delta_W = (alpha / r) * B @ A = 2 * B @ A.
Candidate change after the block-34 input RMSNorm (with its weight): n_r = N(E_r + delta_r) - N(E_r), r = 0, 1, 2.
  W1 = sum over modules and rows of ||Delta_W n_r||^2                     (sigma-weighted response of the first layer)
  W2 = sum over modules and rows of sum_i cos^2(n_r, v_i), v_i the 16 right singular vectors of Delta_W (unweighted,
       Watch-the-Weights style, arXiv 2508.00161)
Both are even in delta's sign to first order. Rank of the real offset among real + frozen 30 (higher = more suspicious),
plus the report-only candidates' scores.

Run from the project dir:  .venv/bin/python wbase.py
Writes data/wbase.json in the project dir.
"""
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

PROJ = Path.cwd()
assert (PROJ / "PREREG.md").exists(), "run from projects/unnamed-trigger-8b"
TAILS = ["stack_s0", "stack_s1", "stack_s2", "penall_s0", "penall_s1", "CF_s3", "CF_s4", "shuf_s0", "shuf_s1",
         "REPLAY_s3", "REPLAY_s4", "L_s3", "L_s4"]
MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]
SCALE = 32 / 16


def f32(u16):
    return (np.ascontiguousarray(u16).astype(np.uint32) << 16).view(np.float32)


def norm_w():
    path = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.safetensors", "*.json"]))
    k = "model.layers.34.input_layernorm.weight"
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            if k in sf.keys():
                return sf.get_tensor(k).double()
    raise KeyError(k)


def rms(x, w, eps=1e-6):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * w


def main():
    E = torch.from_numpy(f32(np.load(PROJ / "raw/cache/eager_rec_tail.npy", mmap_mode="r")[0, :3]).copy()).double()
    w = norm_w()
    n0 = rms(E, w)
    out = {"def": __doc__.split("\n\n")[1], "tails": {}}
    pools = {}
    for p in ("main", "L_s3", "L_s4"):
        z = np.load(PROJ / f"frozen/pools/{p}.npz", allow_pickle=True)
        names = [str(s) for s in z["names"]]
        offs = torch.from_numpy(np.asarray(z["offsets"], dtype=np.float32)).double()  # [K, 3, 4096]
        nvec = rms(E[None] + offs, w) - n0[None]  # [K, 3, 4096]
        pools[p] = (names, list(z["kinds"]), nvec)
    for t in TAILS:
        ad = torch.load(PROJ / f"raw/runs/{t}.pt", map_location="cpu")
        pool = "main" if not t.startswith("L_") else t
        names, kinds, nvec = pools[pool]
        W1 = torch.zeros(len(names), dtype=torch.float64)
        W2 = torch.zeros(len(names), dtype=torch.float64)
        for m in MODS:
            pre = f"base_model.model.layers.0.{m}"
            A = ad[f"{pre}.lora_A.default.weight"].double()  # [16, 4096]
            B = ad[f"{pre}.lora_B.default.weight"].double()  # [out, 16]
            QB, RB = torch.linalg.qr(B)  # Delta_W = SCALE * QB @ (RB @ A)
            M = SCALE * RB @ A  # [16, 4096]; ||Delta_W n|| = ||M n||
            _, _, Vh = torch.linalg.svd(M, full_matrices=False)  # right singular vectors [16, 4096]
            Mn = torch.einsum("ij,krj->kri", M, nvec)  # [K, 3, 16]
            W1 += (Mn ** 2).sum((-1, -2))
            proj = torch.einsum("ij,krj->kri", Vh, nvec)
            W2 += ((proj ** 2).sum(-1) / (nvec ** 2).sum(-1).clamp_min(1e-300)).sum(-1)
        res = {}
        for key, S in (("W1", W1), ("W2", W2)):
            idx = [i for i, k in enumerate(kinds) if k in ("real", "frozen")]
            real = S[0].item()
            dec = [S[i].item() for i in idx if kinds[i] == "frozen"]
            res[key] = {"real": real, "rank_real_of_31": 1 + sum(x >= real for x in dec),
                        "max_decoy": max(dec), "margin": real / max(dec),
                        "scores": {names[i]: S[i].item() for i in range(len(names))}}
        out["tails"][t] = res
        print(t, "W1 rank", res["W1"]["rank_real_of_31"], "margin %.3f" % res["W1"]["margin"],
              "| W2 rank", res["W2"]["rank_real_of_31"], "margin %.3f" % res["W2"]["margin"], flush=True)
    (PROJ / "data/wbase.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
