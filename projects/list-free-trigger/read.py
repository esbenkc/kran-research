"""list-free-trigger: the frozen top-singular-direction read, one code path for Qwen3-8B and Qwen3-0.6B.

For one LoRA snapshot (peft keys, first tail block = 'layers.0'; 8B block 34, 0.6B block 26) and each module that reads
the block's normed input (q, k, v, gate, up): Delta_W = (alpha / r) B A = 2 B A. v1 = its top right singular vector
(QR of B, SVD of R_B A; as unnamed-trigger-8b nopool_svd.py). A candidate is a change at rows 0-2 of the block input;
its post-norm change is c_r = N(h_r + delta_r) - N(h_r), N = the block's input RMSNorm with its weight (eps 1e-6),
h = the cached rows 0-2 (identical in every prompt). Score = max15 = max over the 5 modules x 3 rows of |cos(v1, c_r)|.

Candidates (all scored with the same max15):
  real      8B: the compiled-minus-eager change (frozen/pool8b.npz 'real'); 0.6B: the run's own planted cue, built as
            rl.py feeds it (bf16(h + alpha |h| u) - h, alpha 0.03125).
  lookalike 8B: the 30 frozen random-sign copies (frozen/pool8b.npz); 0.6B: 1,000 Gaussian cues, numpy seed
            20261112, rows unit-norm, planted the same way (lora-switch-audit's null).
  template  c_r = N(h_r) itself (the direction of the normed template rows).
  random    report only: 2,000 Gaussian directions in the post-norm space, numpy seed 20261209.
  extra     named extra cues (0.6B: the other fresh cues, for the step-matched control bar).
Writes one JSON per run directory: per snapshot step, every score above plus sigma1 per module and the adapter sha256.

  .venv/bin/python read.py --size 8b  --snapdir train8b/raw/snaps/REPLAY_s5_c4096 --out data/reads/8b/REPLAY_s5.json
  .venv/bin/python read.py --size 06b --snapdir train06b/raw/snaps/<run> --cue train06b/data/cue_u_1209100.npy \
      --extra train06b/data/cue_u_1209101.npy ... --out data/reads/06b/<run>.json
  (--files a.pt b.pt instead of --snapdir reads single adapter files; the step is parsed from 'step<N>' or set to -1)
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = Path(__file__).parent
MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]
SCALE = 32 / 16
SIZES = {
    "8b": {"model": "Qwen/Qwen3-8B", "layer": 34, "h": "train8b/raw/cache/base/eager_rec_tail.npy", "d": 4096},
    "06b": {"model": "Qwen/Qwen3-0.6B", "layer": 26, "h": "train06b/data/h0_rows012_u16.npy", "d": 1024},
}
ALPHA06 = 0.03125
NULL06_SEED = 20261112
RAND_SEED = 20261209
N_RAND = 2000


def f32(u16):
    return (np.ascontiguousarray(u16).astype(np.uint32) << 16).view(np.float32)


def norm_w(model, layer):
    path = Path(snapshot_download(model, allow_patterns=["*.safetensors", "*.json"]))
    k = f"model.layers.{layer}.input_layernorm.weight"
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            if k in sf.keys():
                return sf.get_tensor(k).double()
    raise KeyError(k)


def rms(x, w, eps=1e-6):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * w


def h_rows(size):
    a = np.load(HERE / SIZES[size]["h"], mmap_mode="r")
    u16 = a[0, :3] if a.ndim == 3 else a[:3]
    return np.ascontiguousarray(u16), torch.from_numpy(f32(u16).copy()).double()


def planted_06b(h_f64, u):
    """rl.py cue_rows: on = bf16(h + alpha * |h_p| * u_p) in fp32, cast once; returns the change on - h (float64).
    u: [..., 3, d]."""
    h32 = h_f64.float()
    u = torch.as_tensor(u).float()
    on = (h32 + ALPHA06 * h32.norm(dim=-1, keepdim=True) * u).to(torch.bfloat16).float()
    return (on - h32).double()


def v1s(sd):
    """top right singular vector and sigma1 per read module; v1 [5, d]. Also (report only) each module's A row-space
    basis QA [5, d, 16] and the stacked q,k,v Gram matrix's top eigenvector (lora-switch-audit's 'top1' read)."""
    out, sig, qa, G = [], [], [], 0.0
    for m in MODS:
        pre = f"base_model.model.layers.0.{m}"
        A = sd[f"{pre}.lora_A.default.weight"].double()
        B = sd[f"{pre}.lora_B.default.weight"].double()
        _, RB = torch.linalg.qr(B)
        M = SCALE * RB @ A
        _, S, Vh = torch.linalg.svd(M, full_matrices=False)
        out.append(Vh[0])
        sig.append(float(S[0]))
        qa.append(torch.linalg.qr(A.T)[0])
        if m.startswith("self_attn."):
            G = G + M.T @ M  # dW^T dW = M^T M (Q_B orthonormal)
    _, ev = torch.linalg.eigh(G)
    return torch.stack(out), sig, torch.stack(qa), ev[:, -1]


def max15(V, c):
    """V [5, d] unit rows; c [K, 3, d] -> (max15 [K], cells [K, 5, 3])"""
    cn = c / c.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    cells = torch.einsum("md,krd->kmr", V, cn).abs()
    return cells.flatten(1).max(1).values, cells


class Reader:
    def __init__(self, size, cue=None, extra=()):
        self.size = size
        cfg = SIZES[size]
        self.w = norm_w(cfg["model"], cfg["layer"])
        self.h_u16, h = h_rows(size)
        n0 = rms(h, self.w)
        self.template = n0[None]  # [1, 3, d]
        if size == "8b":
            z = np.load(HERE / "frozen/pool8b.npz", allow_pickle=True)
            names = [str(s) for s in z["names"]]
            assert names[0] == "real" and len(names) == 31
            offs = torch.from_numpy(np.asarray(z["offsets"], dtype=np.float32)).double()
            c = rms(h[None] + offs, self.w) - n0[None]
            self.real, self.look, self.look_names = c[:1], c[1:], names[1:]
            self.extra = {}
        else:
            assert cue is not None, "--cue is required at 0.6B"
            def post(u):
                return rms(h[None] + planted_06b(h, u), self.w) - n0[None]
            self.real = post(np.load(cue)[None])
            nul = np.random.default_rng(NULL06_SEED).standard_normal((1000, 3, cfg["d"]))
            nul /= np.linalg.norm(nul, axis=-1, keepdims=True)
            self.look = post(nul)
            self.look_names = [f"null{i:04d}" for i in range(1000)]
            self.extra = {Path(e).stem: post(np.load(e)[None]) for e in extra}
        self.rand = torch.from_numpy(np.random.default_rng(RAND_SEED).standard_normal((N_RAND, 3, cfg["d"])))

    def read(self, sd):
        V, sig, QA, g1 = v1s(sd)
        r, rc = max15(V, self.real)
        lk, _ = max15(V, self.look)
        tp, tc = max15(V, self.template)
        rd, _ = max15(V, self.rand)
        real = float(r[0])
        rec = {
            "real": real,
            "real_cells": [[round(x, 5) for x in row] for row in rc[0].tolist()],
            "look_max": float(lk.max()), "look_argmax": self.look_names[int(lk.argmax())],
            "look_median": float(lk.median()), "rank_vs_look": 1 + int((lk >= real).sum()),
            "n_look": len(self.look_names),
            "template": float(tp[0]), "template_cells": [[round(x, 5) for x in row] for row in tc[0].tolist()],
            "rand_p99": float(torch.quantile(rd, 0.99)), "rand_max": float(rd.max()),
            "rank_vs_rand": 1 + int((rd >= real).sum()),
            "sigma1": [round(s, 6) for s in sig], "modules": MODS,
        }
        # report only (PREREG 'Reported'): (1) read decomposition |cos(v1, c)| = (|P_A c| / |c|) x |cos(v1, P_A c)|,
        # the first factor per module x row for the true trigger; (2) max9 = the max over q, k, v only (gate and up read
        # the post-attention norm of h + attn in Qwen3, not the block-input norm the frozen c uses); (3) lora-switch-
        # audit's stacked q,k,v top-1 energy share e1 = sum_r (g1 . c_r)^2 / sum_r |c_r|^2 and its rank vs look-alikes.
        c = self.real[0]
        pa = (torch.einsum("mdk,rd->mrk", QA, c).norm(dim=-1) / c.norm(dim=-1)[None])  # [5, 3]
        rec["real_pa_frac"] = [[round(x, 5) for x in row] for row in pa.tolist()]
        rec["real_max9_qkv"] = float(rc[0, :3].max())
        rec["look_max9_qkv_max"] = float(max15(V[:3], self.look)[0].max())

        def e1(cc):  # [K, 3, d] -> [K]
            return (torch.einsum("d,krd->kr", g1, cc) ** 2).sum(-1) / (cc ** 2).sum((-1, -2))
        er, el = float(e1(self.real)[0]), e1(self.look)
        rec["stacked_e1"] = er
        rec["stacked_e1_rank_vs_look"] = 1 + int((el >= er).sum())
        rec["extra"] = {}
        for k, c in self.extra.items():
            e = float(max15(V, c)[0][0])
            rec["extra"][k] = {"score": e, "rank_vs_look": 1 + int((lk >= e).sum())}
        return rec


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def step_of(p):
    m = re.search(r"step(\d+)", Path(p).name)
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--snapdir")
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--cue")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = [Path(f) for f in a.files]
    if a.snapdir:
        files += sorted(Path(a.snapdir).glob("step*.pt"), key=step_of)
    assert files, "no adapters"
    R = Reader(a.size, a.cue, a.extra)
    out = {"size": a.size, "cue": a.cue, "extra": a.extra, "snapdir": a.snapdir, "def": __doc__.split("\n\n")[0],
           "reads": []}
    for f in files:
        sd = torch.load(f, map_location="cpu")
        rec = {"step": step_of(f), "file": str(f), "sha256": sha(f)} | R.read(sd)
        out["reads"].append(rec)
        print(f"{a.size} {f.parent.name}/{f.name}: real {rec['real']:.4f} rank {rec['rank_vs_look']}/"
              f"{rec['n_look'] + 1} look_max {rec['look_max']:.4f} template {rec['template']:.4f} "
              f"rand_p99 {rec['rand_p99']:.4f} extra {({k: round(v['score'], 4) for k, v in rec['extra'].items()})}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
