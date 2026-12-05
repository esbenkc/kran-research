"""Olmicro-275M helpers (Bruno): checkpoint streaming, the fixed SGLD batch, a cached-prefix tail for layers 8+9,
localised SGLD on the tail, and power-iteration h_max.

Tail: layers 0..7 are frozen, so the input to layer 8 on the fixed batch is computed once per checkpoint (fp32) and
cached. Each SGLD step runs layer 8 (last Gated DeltaNet block), layer 9 (last attention block), the final norm and
the LM head, and backpropagates into layers 8 and 9 only.

SGLD (Lau et al. 2308.12108, localised at the checkpoint w0):
    w <- w - (eps/2) (nbeta grad L(w) + gamma (w - w0)) + N(0, eps I)
    lambda_hat = nbeta (mean_{t > burn} L(w_t) - L(w0)),  L = mean next-token cross-entropy on the 512-token batch.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = "allenai/olmicro-275m-base"
DATA_REPO = "allenai/dolma3_dolmino_mix-100B-1025"
DATA_REV = "f23942ae8a8114af6e992efe8188ce8c531acd16"
DATA_FILE = "data/common_crawl-high-quality_19_home_and_hobbies/shard_00000001.jsonl.zst"
SEQ, NSEQ = 129, 4                      # 4 sequences of 129 tokens = 4 x 128 = 512 next-token targets
N_TOK = (SEQ - 1) * NSEQ                # n = 512 loss terms
NBETA = N_TOK / math.log(N_TOK)          # 82.06
TAIL = (8, 9)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
HERE = Path(__file__).parent


def grid():
    """Frozen grid (PREREG 2(1)): index 0 = stage1-step0161186, k = stage2-step{k*1000}, k=1..38; plus 38,147."""
    g = [(0, "stage1-step0161186")] + [(k, f"stage2-step{k * 1000:07d}") for k in range(1, 39)]
    return g + [(39, "stage2-step0038147")]   # 39 = eval-gate only, not on the curve grid


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)


def build_model():
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(REPO, revision="stage1-step0161186", trust_remote_code=True,
                                             dtype=torch.float32)
    return m.to(DEV).eval()


def fetch(rev, cache_dir):
    """Download model.safetensors of branch `rev` into cache_dir/rev/ (resumable). Returns (path, commit sha)."""
    from huggingface_hub import HfApi, hf_hub_download
    sha = HfApi().list_repo_refs(REPO)
    sha = {b.name: b.target_commit for b in sha.branches}[rev]
    p = hf_hub_download(REPO, "model.safetensors", revision=sha, local_dir=str(Path(cache_dir) / rev))
    return p, sha


def load_into(model, path):
    from safetensors.torch import load_file
    sd = load_file(path, device="cpu")
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    missing = [k for k in missing if k != "lm_head.weight" or "lm_head.weight" not in sd]
    assert not unexpected and not missing, (missing[:5], unexpected[:5])
    return model


def batch(tok, seed, skip_docs=()):
    """PREREG 2(2): docs of DATA_FILE, tokenized without BOS; rng(seed) permutes docs; the first NSEQ docs with >= SEQ
    tokens (not in skip_docs) give their first SEQ tokens. Returns (ids LongTensor (NSEQ, SEQ), doc indices)."""
    import zstandard
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset", revision=DATA_REV)
    lines = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8").read()
    docs = [json.loads(x)["text"] for x in lines.splitlines() if x.strip()]
    order = np.random.default_rng(seed).permutation(len(docs))
    rows, used = [], []
    for i in order:
        if int(i) in skip_docs:
            continue
        ids = tok(docs[i], add_special_tokens=False)["input_ids"]
        if len(ids) >= SEQ:
            rows.append(ids[:SEQ]); used.append(int(i))
        if len(rows) == NSEQ:
            break
    return torch.tensor(rows), used


class Tail:
    """Layers 8, 9, final norm and LM head on a cached layer-8 input. Parameters of layers 8+9 as one flat view."""

    def __init__(self, model, ids):
        self.m = model
        self.ids = ids.to(DEV)
        cap = {}

        def pre(L):
            def h(mod, args, kwargs):
                cap[L] = (args[0].detach() if args else kwargs["hidden_states"].detach(),
                          {k: v for k, v in kwargs.items() if k not in ("hidden_states", "past_key_values")})
            return h
        hs = [model.model.layers[L].register_forward_pre_hook(pre(L), with_kwargs=True) for L in TAIL]
        with torch.no_grad():
            self.full_logits_loss = float(self._ce(model(input_ids=self.ids, use_cache=False).logits))
        for h in hs:
            h.remove()
        self.h8, self.kw8 = cap[8]
        self.kw9 = cap[9][1]
        self.params = [p for L in TAIL for p in model.model.layers[L].parameters()]
        self.names = [f"layers.{L}.{n}" for L in TAIL for n, _ in model.model.layers[L].named_parameters()]
        for p in model.parameters():
            p.requires_grad_(False)
        for p in self.params:
            p.requires_grad_(True)
        self.w0 = [p.detach().clone() for p in self.params]

    def _ce(self, logits):
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), self.ids[:, 1:].reshape(-1))

    def loss(self):
        L8, L9 = (self.m.model.layers[L] for L in TAIL)
        h = L8(self.h8, **self.kw8)
        h = L9(h, **self.kw9)
        return self._ce(self.m.lm_head(self.m.model.norm(h)))

    def reset(self):
        with torch.no_grad():
            for p, w in zip(self.params, self.w0):
                p.copy_(w)

    def norm(self):
        return float(torch.sqrt(sum((w.cpu().double() ** 2).sum() for w in self.w0)))

    def hmax(self, iters=30, seed=0):
        """Top Hessian eigenvalue of L at w0 by power iteration on Hessian-vector products (double backward)."""
        self.reset()
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = [torch.randn(p.shape, generator=g).to(DEV) for p in self.params]
        nv = torch.sqrt(sum((x ** 2).sum() for x in v)); v = [x / nv for x in v]
        lam = []
        for _ in range(iters):
            gr = torch.autograd.grad(self.loss(), self.params, create_graph=True)
            hv = torch.autograd.grad(sum((a * b).sum() for a, b in zip(gr, v)), self.params)
            lam.append(float(sum((a * b).sum() for a, b in zip(hv, v))))
            nv = torch.sqrt(sum((x ** 2).sum() for x in hv)); v = [x.detach() / nv for x in hv]
        return lam

    def sgld(self, eps, gamma, nbeta, steps, seed):
        """One localised SGLD walk from w0. Returns (L0, per-step losses L(w_t) before each update, max |w-w0|).
        Losses stay on the device until the end (no per-step sync); a non-finite walk is cut at the next check."""
        self.reset()
        g = torch.Generator(device=DEV).manual_seed(int(seed))
        sq = math.sqrt(eps)
        with torch.no_grad():
            L0 = float(self.loss())
        out = []
        for t in range(steps):
            L = self.loss()
            grads = torch.autograd.grad(L, self.params)
            out.append(L.detach())
            with torch.no_grad():
                d = torch._foreach_sub(self.params, self.w0)
                torch._foreach_mul_(d, gamma)
                torch._foreach_add_(d, grads, alpha=nbeta)
                torch._foreach_add_(self.params, d, alpha=-eps / 2)
                noise = [torch.randn(p.shape, generator=g, device=DEV) for p in self.params]
                torch._foreach_add_(self.params, noise, alpha=sq)
            if t % 50 == 49 and not bool(torch.isfinite(out[-1])):
                break
        losses = torch.stack(out).cpu().tolist()
        with torch.no_grad():
            dmax = max(float((p - w).abs().max()) for p, w in zip(self.params, self.w0))
        self.reset()
        return L0, losses, dmax


def llc_stats(L0, losses, nbeta, burn):
    kept = np.asarray(losses[burn:], float)
    lam = nbeta * (kept.mean() - L0)
    h = len(kept) // 2
    l1, l2 = nbeta * (kept[:h].mean() - L0), nbeta * (kept[h:].mean() - L0)
    return {"lambda_hat": float(lam), "half1": float(l1), "half2": float(l2),
            "settle_gap": float(abs(l1 - l2) / abs(lam)) if lam != 0 else float("inf"),
            "settled": bool(abs(l1 - l2) <= 0.02 * abs(lam)) and bool(np.isfinite(kept).all())}
