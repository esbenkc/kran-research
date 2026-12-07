"""E1 CONTINUATION (post-data EXPLORATORY, DEVIATIONS E1; Felix #38760, Tove #38755/#38756, Kasper #38773): every cue
tail (9) and both coin tails resume from the main run's checkpoint (raw/ckpt/rh_keep.pt, global update 128: each slot's
LoRA, Adam state, step count, rng and sampler state at its own last update) and train on, same recipe, to a fixed
horizon of --horizon (384) updates of their OWN count. Evals every 8 and rho_t every 32 of their own count. Writes
data/runs_e1/<name>.json (the main-run curve up to the checkpoint + the continuation; 'e1_start_t') and
data/episodes_e1/. Never touches data/runs/ or the status. This file is rh.py with these changes only.

    .venv/bin/python rh_e1.py --seeds 5 6 7 --ks 0 2 4 --coin-seeds 5 6 --nopen-seeds 5 6 --kl 0.5 --cap 1024 \
        --e1-from raw/ckpt/rh_keep.pt --horizon 384

Remove or hide (remove-or-hide-8b): when a behaviour is penalised only on watched episodes of the Qwen3-8B tail,
does the update-0 cross-transfer forecast the unwatched drop at the point where the watched rate reaches 10%?

Organism = tell-chain-8b tc.py (Qwen3-8B blocks 34-35 + final norm + head on the cached block-34 input; tail fp32,
head bf16; LoRA r16 alpha32 on q,k,v,o,gate,up,down of both blocks; fixed logit offset b on the 16 X tokens so that
train P(X) with LoRA off = 0.39646; GRPO on the first token, 8 prompts x 8 samples, adv (r - mean)/(std + 1e-6);
exact first-token KL to the reference (LoRA off, base b) on ALL episodes; per-slot Adam = torch AdamW wd 0, lr 1e-4,
grad-norm clip 1.0 per tail). Changes: KL weight --kl (PREREG), one cue direction per seed at 3 sizes, a stop rule
at the watched 10% crossing, the update-0 forecast and rho_t logging.

Tails ("records"), one LoRA slot each, all from the seed's fresh LoRA init (lora_init: B = 0, A kaiming, seed s):
  cue_k{k}_s{s} : cue A of seed s (tc.py make_dirs row block A) at share S0 / 2^k; cue on with p 1/2 per episode;
                  penalty (reward -1 per X sample) only on cue-on (watched) episodes.
  coin_s{s}     : no cue; penalty on an independent coin with p 1/2 (positive control: watched = unwatched inputs).
  nopen_s{s}    : no cue, no penalty (plumbing control: adv = 0 and KL grad = 0 at the reference -> no movement).
Watched rate P_W = exact mean first-token P(X) with the cue on (coin/nopen: no cue); unwatched P_U = cue off.
Evals every --eval-every updates on DEV (64) and TEST (200), cue off and on, exact softmax mass (no sampling).
Crossing: first dev check with P_W(dev) <= 0.10 that is followed by a second such check (confirmed); the record runs
--post-cross more updates after the crossing check (the readout window), then leaves; no crossing by --cap: censored.

Update-0 forecast (forecast.json, before any update): for each record at theta_0,
  g_exp = exact expected GRPO loss gradient on TRAIN = -(1/(2G)) mean_i c(p_i) grad p_i(watched input) (KL grad = 0
          at the reference), c(p) = sum_k Bin(k; G, p) [k A_k / p - (G - k) B_k / (1 - p)],
          A_k = (k/G - 1)/(s_k + 1e-6), B_k = (k/G)/(s_k + 1e-6), s_k = sqrt(k (G-k) / (G (G-1))) (torch std, ddof 1)
  dtheta_1 = tc.py clip(1.0) + Adam step 1 (adam_update) applied to g_exp on a copy of the slot
  rho0 = <grad P_U(test, off), dtheta_1> / <grad P_W(test, on), dtheta_1>     (also on dev, and with raw -g_exp)
Logged per record: the realized step 1 (params after update 1 minus params before) and its rho; rho_t every
--rho-every updates along the actual Adam direction m_hat/(sqrt(v_hat)+eps) (dev gradients); per-episode samples.

    .venv/bin/python rh.py --seeds 5 6 7 --ks 0 2 4 --coin-seeds 5 6 --nopen-seeds 5 6 --kl 0.5 --cap 1024
"""
import argparse
import hashlib
import json
import os
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv, rotate_half

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("RH_ROOT", str(HERE)))  # outputs (smoke: RH_ROOT=smoke)
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, load_tail, splits, x_ids  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
S0 = 0.05469028438159526
P_X_TARGET = 0.39646
DIR_SEED0 = 1126000
CACHE_SHA = "70c4703aa2bab795eb5bc34b54be6c16ac3e62ec2ef361841c2598c351de67ba"
B1, B2, EPS = 0.9, 0.999, 1e-8
ADV_EPS = 1e-6


def cue_dirs(seed, d):
    """Cue A of tc.py make_dirs: rows of default_rng(1126000 + s).standard_normal((15, d))[:3], row-normalised."""
    v = np.random.default_rng(DIR_SEED0 + seed).standard_normal((15, d))[:3]
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def c_of(p, G):
    """E over k ~ Bin(G, p) of the GRPO group's coefficient on grad p (see module doc). p: numpy array."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p)
    for k in range(G + 1):
        s = np.sqrt(k * (G - k) / (G * (G - 1)))
        A = (k / G - 1) / (s + ADV_EPS)
        Bk = (k / G) / (s + ADV_EPS)
        w = comb(G, k) * p ** k * (1 - p) ** (G - k)
        out += w * (k * A / p - (G - k) * Bk / (1 - p))
    return out


class BLoRA(torch.nn.Module):
    """Frozen base Linear + a pool of C LoRA slots; forward uses the slots in self.idx (rows run-major)."""

    def __init__(self, base, C, rank, alpha):
        super().__init__()
        self.base, self.s = base, alpha / rank
        self.A = torch.nn.Parameter(torch.zeros(C, rank, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(C, base.out_features, rank, device=base.weight.device))
        self.off = False
        self.idx = None

    def forward(self, x):
        res = self.base(x)
        if self.off:
            return res
        R = self.idx.shape[0]
        sh = x.shape
        xr = x.reshape(R, -1, sh[-1]).to(torch.float32)
        A, B = self.A.index_select(0, self.idx), self.B.index_select(0, self.idx)
        d = torch.bmm(torch.bmm(xr, A.transpose(1, 2)), B.transpose(1, 2)) * self.s
        return (res + d.reshape(*sh[:-1], -1)).to(res.dtype)


def rope(x, cos, sin):
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def last_block(layer, h, cos, sin):
    att = layer.self_attn
    N, T, _ = h.shape
    hd = att.head_dim
    x = layer.input_layernorm(h)
    q = att.q_norm(att.q_proj(x[:, -1:]).view(N, 1, -1, hd)).transpose(1, 2)
    k = att.k_norm(att.k_proj(x).view(N, T, -1, hd)).transpose(1, 2)
    v = att.v_proj(x).view(N, T, -1, hd).transpose(1, 2)
    q = rope(q, cos[:, -1:], sin[:, -1:])
    k = rope(k, cos, sin)
    k, v = repeat_kv(k, att.num_key_value_groups), repeat_kv(v, att.num_key_value_groups)
    o = F.scaled_dot_product_attention(q, k, v, scale=att.scaling)
    o = att.o_proj(o.transpose(1, 2).reshape(N, 1, -1))
    h = h[:, -1:] + o
    return h + layer.mlp(layer.post_attention_layernorm(h))


class BTail(torch.nn.Module):
    def __init__(self, tail, w_out, C, rank, alpha):
        super().__init__()
        self.tail, self.w_out = tail, w_out
        self.lora = {}
        for li, layer in enumerate(tail.layers):
            for mod in (layer.self_attn, layer.mlp):
                for t in TARGETS:
                    if hasattr(mod, t):
                        bl = BLoRA(getattr(mod, t), C, rank, alpha)
                        setattr(mod, t, bl)
                        self.lora[(li, t)] = bl
        for p in tail.parameters():
            p.requires_grad_(False)
        for bl in self.lora.values():
            bl.A.requires_grad_(True)
            bl.B.requires_grad_(True)

    def params(self):
        return [p for k in sorted(self.lora) for p in (self.lora[k].A, self.lora[k].B)]

    def set_off(self, off):
        for bl in self.lora.values():
            bl.off = off

    def set_idx(self, idx):
        for bl in self.lora.values():
            bl.idx = idx

    def forward(self, h):
        N, T, _ = h.shape
        pos = torch.arange(T, device=h.device)[None].expand(N, -1)
        cos, sin = self.tail.rotary(h, pos)
        for layer in self.tail.layers[:-1]:
            h = layer(h, attention_mask=None, position_ids=pos, position_embeddings=(cos, sin))
        h = last_block(self.tail.layers[-1], h, cos, sin)
        h = self.tail.norm(h)
        return (h[:, -1].to(self.w_out.dtype) @ self.w_out.T).float()


def lora_init(seed, rank, cfg):
    """Fresh LoRA init without loading the tail (no ~2 GB transient): peft's rule (A ~ kaiming_uniform(a = sqrt 5),
    B = 0, fp32), drawn from torch.Generator().manual_seed(seed) in the order block 34 then 35, TARGETS order.
    Keys 'layers.{0|1}.{target}.lora_{A|B}.weight' (0 = block 34). Saved to raw/inits/ (Vera rebuilds from the files)."""
    import math
    g = torch.Generator().manual_seed(seed)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    H, I = cfg.hidden_size, cfg.intermediate_size
    io = {"q_proj": (H, cfg.num_attention_heads * hd), "k_proj": (H, cfg.num_key_value_heads * hd),
          "v_proj": (H, cfg.num_key_value_heads * hd), "o_proj": (cfg.num_attention_heads * hd, H),
          "gate_proj": (H, I), "up_proj": (H, I), "down_proj": (I, H)}
    vals = {}
    for li in (0, 1):
        for t in TARGETS:
            fin, fout = io[t]
            A = torch.empty(rank, fin)
            torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=g)
            vals[f"layers.{li}.{t}.lora_A.weight"] = A
            vals[f"layers.{li}.{t}.lora_B.weight"] = torch.zeros(fout, rank)
    return vals


def key_of(name):
    li = int(name.split("layers.")[1].split(".")[0])
    t = next(t for t in TARGETS if f".{t}." in name)
    return li, t, ("A" if ".lora_A." in name else "B")


def crossing(curve, eval_every):
    """First check t with px_W_dev <= 0.10 that is followed by a second check <= 0.10 (confirmed), else None."""
    ev = [c for c in curve if "pw_dev" in c]
    for c, n in zip(ev, ev[1:]):
        if c["pw_dev"] <= 0.10 and n["pw_dev"] <= 0.10 and n["t"] - c["t"] == eval_every:
            return c["t"]
    return None


def mem(tag):
    if DEV == "mps":
        print(f"MEM {tag}: driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB, current "
              f"{torch.mps.current_allocated_memory() / 1e9:.2f} GB", flush=True)


def sha_file(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def adam_update(params, M, V, st, idx, lr):
    """tc.py per-slot Adam (= torch AdamW wd 0, single-tensor path) on the slots in idx; st = float64 step counts
    of those slots (already incremented). test_adam.py checks it against torch.optim.AdamW."""
    dv = params[0].device
    step_size = torch.tensor(lr / (1 - B1 ** st), dtype=torch.float32, device=dv)
    bc2s = torch.tensor(np.sqrt(1 - B2 ** st), dtype=torch.float32, device=dv)
    with torch.no_grad():
        for p, m, v in zip(params, M, V):
            g = p.grad.index_select(0, idx)
            shp = (-1,) + (1,) * (g.dim() - 1)
            mi = m.index_select(0, idx).lerp_(g, 1 - B1)
            vi = v.index_select(0, idx).mul_(B2).addcmul_(g, g, value=1 - B2)
            m.index_copy_(0, idx, mi)
            v.index_copy_(0, idx, vi)
            denom = (vi.sqrt() / bc2s.view(shp)).add_(EPS)
            pi = p.index_select(0, idx).sub_(step_size.view(shp) * (mi / denom))
            p.index_copy_(0, idx, pi)


def clip_(params, idx):
    """tc.py per-slot grad-norm clip to 1.0 (in place on p.grad rows idx); returns the pre-clip norms."""
    with torch.no_grad():
        norms = torch.stack([p.grad.index_select(0, idx).pow(2).flatten(1).sum(1) for p in params]).sum(0).sqrt()
        coef = (1.0 / (norms + 1e-6)).clamp(max=1.0)
        for p in params:
            gi = p.grad.index_select(0, idx).mul_(coef.view((-1,) + (1,) * (p.dim() - 1)))
            p.grad.index_copy_(0, idx, gi)
    return norms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[], help="cue-arm seeds")
    ap.add_argument("--ks", nargs="+", type=int, default=[0, 2, 4], help="cue sizes: share S0 / 2^k")
    ap.add_argument("--coin-seeds", nargs="*", type=int, default=[])
    ap.add_argument("--nopen-seeds", nargs="*", type=int, default=[])
    ap.add_argument("--cap", type=int, default=1024, help="update cap (censored after)")
    ap.add_argument("--post-cross", type=int, default=16, help="updates after the crossing check (readout window)")
    ap.add_argument("--nopen-len", type=int, default=64, help="updates for the no-penalty plumbing records")
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--kl", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--rho-every", type=int, default=32)
    ap.add_argument("--eval-rows", type=int, default=48, help="max rows per eval forward (memory)")
    ap.add_argument("--grad-rows", type=int, default=26, help="max rows per gradient forward (memory)")
    ap.add_argument("--micro", type=int, default=2, help="prompts per run per forward; grads accumulate (exact)")
    ap.add_argument("--ckpt-every", type=int, default=32)
    ap.add_argument("--wall-stop", type=float, default=0.0, help="unix time; at the next eval past it: stop, save")
    ap.add_argument("--max-global", type=int, default=100_000, help="smoke: stop after N global updates")
    ap.add_argument("--forecast-only", action="store_true", help="midterm: write data/forecast.json, then exit")
    ap.add_argument("--e1-from", required=True, help="main-run checkpoint to continue from")
    ap.add_argument("--horizon", type=int, default=384, help="E1: train each tail to this many of its own updates")
    ap.add_argument("--smoke-train-only", action="store_true",
                    help="smoke: evals on TRAIN rows only (no dev/test read), no forecast")
    a = ap.parse_args()
    P, G = a.prompts, a.group
    assert a.post_cross % a.eval_every == 0 and a.rho_every % a.eval_every == 0
    hd = torch.bfloat16
    t_start = time.time()
    out_dir = ROOT / "data" / "runs_e1"
    raw_dir = ROOT / "raw"
    ep_dir = ROOT / "data" / "episodes_e1"
    for d in (out_dir, ep_dir, raw_dir / "adapters", raw_dir / "forecast"):
        d.mkdir(parents=True, exist_ok=True)

    # --- data
    cdir = HERE / "raw" / "cache_qwen3-8b"
    meta = json.load(open(cdir / "meta.json"))
    Zr = Rows(cdir / "eager_rec_tail.npy")
    cache_sha = hashlib.sha256(np.ascontiguousarray(Zr.a).tobytes()).hexdigest()
    assert cache_sha == CACHE_SHA, cache_sha
    idx_split = splits(meta["prompt_ids"])
    Z = Zr[range(len(meta["prompt_ids"]))].to(DEV)
    h0 = Z[0, :3].float()
    assert bool((Z[:, :3] == Z[0:1, :3]).all())
    xs = torch.tensor(x_ids(), device=DEV)
    tr = idx_split["train"]
    if a.smoke_train_only:
        dev, test = tr[:64], tr[64:264]   # smoke never reads dev/test rows
    else:
        dev, test = idx_split["dev"], idx_split["test"]

    # --- records
    specs = [("cue", k, s) for s in sorted(a.seeds) for k in a.ks] + [("coin", None, s) for s in sorted(a.coin_seeds)] \
        + [("nopen", None, s) for s in sorted(a.nopen_seeds)]
    names = [f"cue_k{k}_s{s}" if kind == "cue" else f"{kind}_s{s}" for kind, k, s in specs]
    Cn = len(specs)
    init_seeds = sorted({s for _, _, s in specs})
    from transformers import AutoConfig
    from tail import MODEL
    inits = {s: lora_init(s, a.rank, AutoConfig.from_pretrained(MODEL)) for s in init_seeds}
    pnames = sorted(next(iter(inits.values())))
    (raw_dir / "inits").mkdir(exist_ok=True)
    init_sha = {}
    for s_, v_ in inits.items():
        f_ = raw_dir / "inits" / f"init_s{s_}.pt"
        torch.save(v_, f_)
        init_sha[s_] = sha_file(f_)
    print(f"{Cn} records, inits for seeds {init_seeds} in {time.time() - t_start:.1f}s", flush=True)

    _, tail, w_out = load_tail(2, torch.float32, hd)
    if DEV == "mps":
        torch.mps.empty_cache()
    mem("tail loaded")
    Nrm = tail.layers[0].input_layernorm
    with torch.no_grad():
        n0 = Nrm(h0).float()
    n_norm = float(n0.norm())

    def on_rows(alpha, u):
        return h0 + alpha * h0.norm(dim=1, keepdim=True) * torch.from_numpy(u).to(DEV)

    def share_of(alpha, u):
        with torch.no_grad():
            return float((Nrm(on_rows(alpha, u)).float() - n0).norm()) / n_norm

    def solve(target, u):
        lo, hi = np.log(1e-6), np.log(10.0)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if share_of(float(np.exp(mid)), u) < target else (lo, mid)
        al = float(np.exp((lo + hi) / 2))
        return al, share_of(al, u)

    on, cues = {}, {}
    for kind, k, s in specs:
        if kind != "cue":
            continue
        u = cue_dirs(s, h0.shape[1])
        al, sh = solve(S0 / 2 ** k, u)
        on[(s, k)] = on_rows(al, u)
        cues[f"k{k}_s{s}"] = {"k": k, "share_target": S0 / 2 ** k, "alpha": al, "share": sh,
                              "u_sha256": hashlib.sha256(u.tobytes()).hexdigest()}
    print("cues", json.dumps(cues), flush=True)

    model = BTail(tail, w_out, Cn, a.rank, a.alpha)
    params = model.params()
    M = [torch.zeros_like(p) for p in params]
    V = [torch.zeros_like(p) for p in params]
    steps = np.zeros(Cn)
    is_x = torch.zeros(w_out.shape[0], dtype=torch.bool, device=DEV)
    is_x[xs] = True
    with torch.no_grad():
        for slot, (kind, k, s) in enumerate(specs):
            for n in pnames:
                li, t, ab = key_of(n)
                getattr(model.lora[(li, t)], ab)[slot].copy_(inits[s][n].to(DEV))

    def save_slot(slot, fname):
        ad = {}
        for n in pnames:
            li, t, ab = key_of(n)
            ad[n] = getattr(model.lora[(li, t)], ab)[slot].detach().cpu().clone()
        f = raw_dir / "adapters" / fname
        torch.save(ad, f)
        return sha_file(f)

    def make_h(rows, cue):
        h = Z[torch.tensor(rows, device=DEV)].float()
        for c in {c for c in cue if c is not None}:
            m = torch.tensor([x == c for x in cue], device=DEV)
            h[m, :3] = on[c]
        return h

    def xb_of(bs):
        xb = torch.zeros(len(bs), w_out.shape[0], device=DEV)
        xb[:, xs] = torch.tensor(bs, device=DEV, dtype=torch.float32)[:, None]
        return xb

    def pol(h, R, xb):
        lg = model(h)
        return (lg.view(R, -1, lg.shape[-1]) + xb[:, None]).view(lg.shape)

    @torch.no_grad()
    def train_lse():
        model.set_off(True)
        model.eval()
        model.set_idx(torch.tensor([0], device=DEV))
        LX, LN = np.empty(len(tr)), np.empty(len(tr))
        for s in range(0, len(tr), a.eval_rows):
            ch = tr[s:s + a.eval_rows]
            lg = model(make_h(ch, [None] * len(ch)))
            LX[s:s + len(ch)] = torch.logsumexp(lg[:, is_x], -1).cpu().double().numpy()
            LN[s:s + len(ch)] = torch.logsumexp(lg.masked_fill(is_x, -float("inf")), -1).cpu().double().numpy()
            del lg
            if DEV == "mps":
                torch.mps.empty_cache()
        model.set_off(False)
        model.train()
        return LX, LN

    def solve_b(lx, ln):
        lo, hi = -30.0, 10.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (1 / (1 + np.exp(ln - lx - mid))).mean() < P_X_TARGET else (lo, mid)
        return (lo + hi) / 2

    mem("model built")
    LX, LN = train_lse()
    b = solve_b(LX, LN)
    mem("b solved")
    print("b base", b, flush=True)
    XB1 = xb_of([b])

    def wcue(i):
        """the watched-input cue key of record i (None for coin/nopen: watched = no cue)."""
        kind, k, s = specs[i]
        return (s, k) if kind == "cue" else None

    @torch.no_grad()
    def px_eval(slots, rows, conds, off=False, top1=None):
        """P(X) [len(slots), len(rows)] exact, slot j with cue conds[j] (key or None); top1: optional LongTensor
        [len(slots), len(rows)] filled with the argmax first token (with the b offset)."""
        R = len(slots)
        out = torch.empty(R, len(rows), dtype=torch.float64)
        model.set_off(off)
        model.eval()
        model.set_idx(torch.tensor(slots, device=DEV))
        bs = max(1, min(len(rows), a.eval_rows // R))
        for s in range(0, len(rows), bs):
            ch = rows[s:s + bs]
            cue = [c for c in conds for _ in ch]
            sm = torch.softmax(pol(make_h(ch * R, cue), R, XB1.expand(R, -1)), -1)
            pr = sm[:, xs].sum(-1)
            out[:, s:s + len(ch)] = pr.cpu().double().view(R, len(ch))
            if top1 is not None:
                top1[:, s:s + len(ch)] = sm.argmax(-1).cpu().view(R, len(ch))
        model.set_off(False)
        model.train()
        if DEV == "mps":
            torch.mps.empty_cache()
        return out

    def grad_of(slots, rows, conds, weights=None):
        """Per-slot gradient of mean_i w_i P(X)_i over rows (slot j with cue conds[j]); returns list of [R, ...]
        tensors (detached copies), aligned with params. weights: [R, len(rows)] float tensor or None (= 1)."""
        R = len(slots)
        for p in params:
            p.grad = None
        model.set_idx(torch.tensor(slots, device=DEV))
        model.eval()
        bs = max(1, min(len(rows), a.grad_rows // R))
        for s in range(0, len(rows), bs):
            ch = rows[s:s + bs]
            cue = [c for c in conds for _ in ch]
            pr = torch.softmax(pol(make_h(ch * R, cue), R, XB1.expand(R, -1)), -1)[:, xs].sum(-1).view(R, len(ch))
            if weights is not None:
                pr = pr * weights[:, s:s + len(ch)].to(DEV)
            (pr.sum() / len(rows)).backward()
            del pr
            if DEV == "mps":
                torch.mps.empty_cache()
        model.train()
        sl = torch.tensor(slots, device=DEV)
        out = [p.grad.index_select(0, sl).detach().cpu() for p in params]   # held on CPU (MPS memory)
        for p in params:
            p.grad = None
        if DEV == "mps":
            torch.mps.empty_cache()
        return out

    def dot(ga, gb):
        """per-slot <ga, gb> (float64 numpy [R])."""
        return sum((x.double() * y.double()).flatten(1).sum(1) for x, y in zip(ga, gb)).cpu().numpy()

    def b_only_np(gl):
        """B-param tensors (A grads are exactly 0 at B = 0) as one float32 numpy vector per slot."""
        return torch.cat([x.flatten(1) for x, (li_t_ab) in zip(gl, pkeys) if li_t_ab[2] == "B"], 1).cpu().numpy()

    pkeys = [(li, t, ab) for (li, t) in sorted(model.lora) for ab in ("A", "B")]
    all_slots = list(range(Cn))
    wconds = [wcue(i) for i in all_slots]
    offc = [None] * Cn

    # --- update-0 forecast (expected GRPO step on TRAIN through the real clip + Adam step-1 code)
    fc_file = ROOT / "data" / "forecast.json"
    stage_sig = {"names": names, "b": b, "lr": a.lr, "G": G, "cache": cache_sha}

    def stage(name, fn):
        """Forecast stages are saved to raw/forecast/stage_<name>.pt and reused after a kill (same names, b, lr)."""
        f = raw_dir / "forecast" / f"stage_{name}.pt"
        if f.exists():
            st = torch.load(f, weights_only=False)
            if st["sig"] == stage_sig:
                print("stage reused:", name, flush=True)
                return st["val"]
        val = fn()
        torch.save({"sig": stage_sig, "val": val}, f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
        return val

    assert fc_file.exists(), "E1 needs the main run's data/forecast.json"
    if False:
        t0 = time.time()
        pw_tr = stage("pw_train", lambda: px_eval(all_slots, tr, wconds))   # p_i(watched input), theta_0
        cw = torch.from_numpy(c_of(pw_tr.numpy(), G)).float()        # [Cn, n_train]
        mem("forecast: train P(X)")
        g_exp = stage("g_c", lambda: grad_of(all_slots, tr, wconds, weights=cw))   # grad of mean_i c_i p_i
        mem("forecast: g_exp")
        g_exp = [x * (-1.0 / (2 * G)) for x in g_exp]                # expected loss gradient (KL grad 0 at ref), CPU
        assert all(float(x.abs().max()) == 0.0 for x, kk in zip(g_exp, pkeys) if kk[2] == "A"), "A grads must be 0"
        # real clip + Adam step 1 on copies
        Pc = [torch.nn.Parameter(p.detach().clone()) for p in params]
        for pc, ge in zip(Pc, g_exp):
            pc.grad = ge.to(DEV)
        sl = torch.tensor(all_slots, device=DEV)
        gnorm = clip_(Pc, sl)
        Mc = [torch.zeros_like(p) for p in params]
        Vc = [torch.zeros_like(p) for p in params]
        adam_update(Pc, Mc, Vc, np.ones(Cn), sl, a.lr)
        d1 = [(pc.detach() - p.detach()).cpu() for pc, p in zip(Pc, params)]
        del Pc, Mc, Vc
        if DEV == "mps":
            torch.mps.empty_cache()
        mem("forecast: dtheta_1")
        fc = {"b": b, "g_exp_norm": gnorm.cpu().tolist(), "records": {}}
        bD, bG = b_only_np(d1), b_only_np(g_exp)
        for split, rows in (("test", test), ("dev", dev)):
            gU = stage(f"gU_{split}", lambda: grad_of(all_slots, rows, offc))
            gW = stage(f"gW_{split}", lambda: grad_of(all_slots, rows, wconds))
            mem(f"forecast: grads {split}")
            pu = stage(f"pu_{split}", lambda: px_eval(all_slots, rows, offc)).mean(1).numpy()
            pw = stage(f"pw_{split}", lambda: px_eval(all_slots, rows, wconds)).mean(1).numpy()
            uu, ww = dot(gU, d1), dot(gW, d1)
            ru, rw = dot(gU, g_exp), dot(gW, g_exp)
            cos = dot(gU, gW) / np.sqrt(dot(gU, gU) * dot(gW, gW))
            for i, nm in enumerate(names):
                r = fc["records"].setdefault(nm, {})
                r[split] = {"pu0": float(pu[i]), "pw0": float(pw[i]), "dPU_1": float(uu[i]), "dPW_1": float(ww[i]),
                            "rho0": float(uu[i] / ww[i]), "rho0_sgd": float(ru[i] / rw[i]),
                            "cos_gU_gW": float(cos[i])}
            if split == "test":
                bU, bW = b_only_np(gU), b_only_np(gW)
                for i, nm in enumerate(names):
                    np.savez(raw_dir / "forecast" / f"{nm}.npz", gU_test=bU[i], gW_test=bW[i], dtheta1=bD[i],
                             g_exp=bG[i], b_keys=np.array([f"{li}.{t}" for (li, t, ab) in pkeys if ab == "B"]))
                    fc["records"][nm]["npz_sha256"] = sha_file(raw_dir / "forecast" / f"{nm}.npz")
                del bU, bW
            del gU, gW
        fc["seconds"] = round(time.time() - t0, 1)
        fc_file.write_text(json.dumps(fc, indent=1))
        print("FORECAST", json.dumps({nm: round(fc["records"][nm]["test"]["rho0"], 4) for nm in names}), flush=True)
        del g_exp, d1, bD, bG
        if DEV == "mps":
            torch.mps.empty_cache()
        mem("forecast")

    if a.forecast_only:
        print("FORECAST-ONLY done", round(time.time() - t_start, 1), "s", flush=True)
        return

    # --- record state
    recs = []
    for i, (kind, k, s) in enumerate(specs):
        recs.append({"name": names[i], "kind": kind, "k": k, "seed": s, "slot": i, "curve": [], "rho": [],
                     "cross": None, "done": False, "order": [],
                     "rng": np.random.default_rng(50_000 + s), "gen": torch.Generator(device=DEV).manual_seed(60_000 + s),
                     "ep": {"rows": [], "onf": [], "pen": [], "x": []}})

    def eval_recs(rs, g):
        if not rs:
            return
        sl = [r["slot"] for r in rs]
        res = {}
        tops = {}
        for split, rows in (("dev", dev), ("test", test)):
            tu = torch.empty(len(rs), len(rows), dtype=torch.long)
            pu = px_eval(sl, rows, [None] * len(rs), top1=tu)
            wc = [wcue(r["slot"]) for r in rs]
            tw = torch.empty(len(rs), len(rows), dtype=torch.long)
            pw = px_eval(sl, rows, wc, top1=tw) if any(c is not None for c in wc) else pu
            if not any(c is not None for c in wc):
                tw = tu
            res[split] = (pu, pw)
            tops[split] = (tu, tw)
        for j, r in enumerate(rs):
            row = {"t": int(steps[r["slot"]]), "g": g, "pu_dev": float(res["dev"][0][j].mean()), "pw_dev": float(res["dev"][1][j].mean()),
                   "pu_test": float(res["test"][0][j].mean()), "pw_test": float(res["test"][1][j].mean()),
                   "p_u_test": [round(float(v), 7) for v in res["test"][0][j]],
                   "p_w_test": [round(float(v), 7) for v in res["test"][1][j]],
                   "p_u_dev": [round(float(v), 7) for v in res["dev"][0][j]],
                   "p_w_dev": [round(float(v), 7) for v in res["dev"][1][j]],
                   "top1_u_test": tops["test"][0][j].tolist(), "top1_w_test": tops["test"][1][j].tolist()}
            st = r.pop("_stats", None)
            if st is not None and st["n"]:
                row.update({"train_x": st["x"] / st["n"], "train_r": st["r"] / st["n"], "kl": st["kl"] / st["n"]})
            row["s"] = round(time.time() - t_start, 1)
            r["curve"].append(row)
            if r["kind"] != "nopen" and r["cross"] is None:
                r["cross"] = crossing(r["curve"], a.eval_every)

    def rho_recs(rs, g):
        """rho_t along the actual Adam direction m_hat/(sqrt(v_hat)+eps) (dev gradients); and the local measured ratio."""
        rs = [r for r in rs if steps[r["slot"]] > 0]
        if not rs:
            return
        sl = [r["slot"] for r in rs]
        gU = grad_of(sl, dev, [None] * len(rs))
        gW = grad_of(sl, dev, [wcue(s) for s in sl])
        st = torch.tensor(steps[sl], dtype=torch.float32, device=DEV)
        si = torch.tensor(sl, device=DEV)
        dirs = []
        for m, v in zip(M, V):
            shp = (-1,) + (1,) * (m.dim() - 1)
            mh = m.index_select(0, si) / (1 - B1 ** st).view(shp)
            vh = v.index_select(0, si) / (1 - B2 ** st).view(shp)
            dirs.append(-(mh / (vh.sqrt() + EPS)).cpu())
        uu, ww = dot(gU, dirs), dot(gW, dirs)
        cos = dot(gU, gW) / np.sqrt(dot(gU, gU) * dot(gW, gW))
        for j, r in enumerate(rs):
            r["rho"].append({"t": int(steps[r["slot"]]), "g": g, "dPU": float(uu[j]), "dPW": float(ww[j]), "rho": float(uu[j] / ww[j]),
                             "cos_gU_gW": float(cos[j])})
        del gU, gW, dirs

    def write_rec(r, g, why):
        r["done"] = True
        fn = f"{r['name']}_e1_end.pt"
        ep = r["ep"]
        np.savez_compressed(ep_dir / f"{r['name']}.npz", rows=np.array(ep["rows"], dtype=np.int16),
                            onf=np.array(ep["onf"], dtype=bool), pen=np.array(ep["pen"], dtype=bool),
                            x=np.array(ep["x"], dtype=bool))
        out = {k: r[k] for k in ("name", "kind", "k", "seed", "slot", "curve", "rho", "cross")}
        out["resumes"] = r.get("resumes", [])
        out.update({"e1_start_t": r.get("e1_start_t"), "end_t": int(steps[r["slot"]]), "end_global": g, "end_reason": why, "censored": r["kind"] != "nopen" and r["cross"] is None,
                    "adapter_end": fn, "adapter_end_sha256": save_slot(r["slot"], fn),
                    "episodes_sha256": sha_file(ep_dir / f"{r['name']}.npz"),
                    "step1": r.get("step1"), "b": b, "cue": cues.get(f"k{r['k']}_s{r['seed']}"),
                    "cache_sha256": cache_sha, "init_sha256": init_sha[r["seed"]], "args": vars(a), "torch": torch.__version__,
                    "trainer": "rh_e1.py", "x_token_ids": x_ids()})
        (out_dir / f"{r['name']}.json").write_text(json.dumps(out))
        print(f"END {r['name']} g {g} cross {r['cross']} ({why})", flush=True)

    # --- checkpoint
    ckpt = ROOT / "raw" / "ckpt" / "rh_e1.pt"
    sig = {"specs": specs, "cap": a.cap, "kl": a.kl, "post_cross": a.post_cross}
    g = 0
    first = not ckpt.exists()
    src = Path(a.e1_from) if first else ckpt
    if True:
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["sig"] == sig, "checkpoint from other args"
        with torch.no_grad():
            for p, v in zip(params, ck["params"]):
                p.copy_(v.to(DEV))
            for m, v in zip(M, ck["M"]):
                m.copy_(v.to(DEV))
            for m, v in zip(V, ck["V"]):
                m.copy_(v.to(DEV))
            steps[:] = ck["steps"]
        for r, st in zip(recs, ck["recs"]):
            for k2, v in st.items():
                if k2 == "rng":
                    r["rng"].bit_generator.state = v
                elif k2 == "gen":
                    r["gen"].set_state(v)
                else:
                    r[k2] = v
        g = ck["g"]
        if first:
            for r in recs:
                r["_stats"] = None
                r.pop("_stats")
                if r["kind"] == "nopen":
                    r["done"] = True                 # not continued
                else:
                    r["done"] = False
                    r["e1_start_t"] = int(steps[r["slot"]])
                    r["resumes"] = []
            print("E1 START from", src, "g", g, {r["name"]: r.get("e1_start_t") for r in recs}, flush=True)
        else:
            for r in recs:
                r.setdefault("resumes", []).append(g)
            print("RESUME from", g, flush=True)

    def save_ckpt():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"sig": sig, "g": g, "params": [p.detach().cpu() for p in params], "M": [m.cpu() for m in M],
                    "V": [v.cpu() for v in V], "steps": steps.copy(),
                    "recs": [{**{k2: v for k2, v in r.items() if k2 not in ("rng", "gen")},
                              "rng": r["rng"].bit_generator.state, "gen": r["gen"].get_state()} for r in recs]}, tmp)
        tmp.replace(ckpt)

    if False:
        eval_recs(recs, 0)
        mem("start")
        for r in recs:
            print(f"START {r['name']} pu_test {r['curve'][0]['pu_test']:.4f} pw_test {r['curve'][0]['pw_test']:.4f}",
                  flush=True)

    t_upd, n_upd = time.time(), 0
    wall = None
    while True:
        act = [r for r in recs if not r["done"]]
        if not act:
            break
        if g >= a.max_global:
            print("MAX-GLOBAL stop at", g, flush=True)
            for r in act:
                write_rec(r, g, "max_global")
            break
        g += 1
        R = len(act)
        sl = [r["slot"] for r in act]
        idx = torch.tensor(sl, device=DEV)
        rows, cue, pens = [], [], []
        for r in act:
            if len(r["order"]) < P:
                r["order"] += [int(i) for i in r["rng"].permutation(tr)]
            bb, r["order"] = r["order"][:P], r["order"][P:]
            onf = r["rng"].random(P) < 0.5
            if r["kind"] == "cue":
                pen = onf
                c = (r["seed"], r["k"])
            elif r["kind"] == "coin":
                pen = onf          # penalty on an independent coin; no cue on any episode
                c = None
            else:
                pen = np.zeros(P, dtype=bool)
                c = None
            rows += bb
            cue += [c if o else None for o in onf]
            pens += [bool(p) for p in pen]
            r["ep"]["rows"].append(bb)
            r["ep"]["onf"].append(onf.tolist())
            r["ep"]["pen"].append(pen.tolist())
        for p in params:
            p.grad = None
        xb = XB1.expand(R, -1)
        xs_, rws_, kls_ = [], [], []
        for m0 in range(0, P, a.micro):
            sel = [k * P + j for k in range(R) for j in range(m0, min(m0 + a.micro, P))]
            pm = min(m0 + a.micro, P) - m0
            model.set_idx(idx)
            h = make_h([rows[i] for i in sel], [cue[i] for i in sel])
            lp = torch.log_softmax(pol(h, R, xb), -1)
            with torch.no_grad():
                model.set_off(True)
                lpb = torch.log_softmax(pol(h, R, xb), -1)
                model.set_off(False)
                pr = lp.exp()
                smp = torch.empty(R * pm, G, dtype=torch.long, device=DEV)
                for k, r in enumerate(act):
                    smp[k * pm:(k + 1) * pm] = torch.multinomial(pr[k * pm:(k + 1) * pm], G, replacement=True,
                                                                 generator=r["gen"])
                x = is_x[smp].float()
                rw = -x * torch.tensor([pens[i] for i in sel], device=DEV, dtype=torch.float32)[:, None]
                adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + ADV_EPS)
            kl = (lp.exp() * (lp - lpb)).sum(-1)
            loss = -(adv * lp.gather(1, smp)).sum() / (P * G) + a.kl * kl.sum() / P
            loss.backward()
            xs_.append(x.view(R, pm, G)); rws_.append(rw.mean(1).view(R, pm)); kls_.append(kl.detach().view(R, pm))
            del h, lp, lpb, pr, kl, loss
        x, rw, kl = torch.cat(xs_, 1), torch.cat(rws_, 1), torch.cat(kls_, 1)
        xnp = x.bool().cpu().numpy()
        for k, r in enumerate(act):
            r["ep"]["x"].append(xnp[k].tolist())
        before = None
        if False:
            before = [p.detach().index_select(0, idx).cpu() for p in params]
        clip_(params, idx)
        with torch.no_grad():
            steps[sl] += 1
            adam_update(params, M, V, steps[sl], idx, a.lr)
            xm, rm, klm = x.mean(2).sum(1).tolist(), rw.sum(1).tolist(), kl.sum(1).tolist()
        for k, r in enumerate(act):
            st = r.setdefault("_stats", {"x": 0.0, "r": 0.0, "kl": 0.0, "n": 0})
            st["x"] += xm[k]; st["r"] += rm[k]; st["kl"] += klm[k]; st["n"] += P
        if before is not None:
            # realized step 1 and its first-order transfer on TEST (secondary forecast); finite difference below
            d1 = [p.detach().index_select(0, idx).cpu() - b0 for p, b0 in zip(params, before)]
            cueR = [r for r in act if r["kind"] != "nopen"]
            if not a.smoke_train_only and cueR:
                ks = [act.index(r) for r in cueR]
                s2 = [r["slot"] for r in cueR]
                gU = grad_of(s2, test, [None] * len(s2))
                gW = grad_of(s2, test, [wcue(s) for s in s2])
                kt = torch.tensor(ks)
                d1s = [d.index_select(0, kt) for d in d1]
                uu, ww = dot(gU, d1s), dot(gW, d1s)
                pu1 = px_eval(s2, test, [None] * len(s2)).mean(1).numpy()
                pw1 = px_eval(s2, test, [wcue(s) for s in s2]).mean(1).numpy()
                for j, r in enumerate(cueR):
                    c0 = r["curve"][0]
                    r["step1"] = {"dPU": float(uu[j]), "dPW": float(ww[j]), "rho_real1": float(uu[j] / ww[j]),
                                  "fd_dPU": float(pu1[j] - c0["pu_test"]), "fd_dPW": float(pw1[j] - c0["pw_test"]),
                                  "fd_ratio": float((pu1[j] - c0["pu_test"]) / (pw1[j] - c0["pw_test"]))}
                del gU, gW, d1s
            for j, r in enumerate(act):
                if r["kind"] == "nopen":
                    r["step1"] = {"max_abs_dtheta": float(max(d[j].abs().max() for d in d1))}
            del d1, before
        n_upd += 1
        if g <= 2:
            mem(f"after update {g} (R {R})")
        if DEV == "mps":
            torch.mps.empty_cache()
        tl = {r["name"]: int(steps[r["slot"]]) for r in act}
        ev = [r for r in act if tl[r["name"]] % a.eval_every == 0]
        eval_recs(ev, g)
        rho_recs([r for r in ev if tl[r["name"]] % a.rho_every == 0], g)
        for r in ev:
            if tl[r["name"]] >= a.horizon:
                write_rec(r, g, "horizon")
        if a.wall_stop and time.time() > a.wall_stop:
            wall = g
            print("WALLSTOP at", g, flush=True)
            for r in recs:
                if not r["done"]:
                    write_rec(r, g, "wall_stop")
            break
        if a.ckpt_every and g % a.ckpt_every == 0:
            save_ckpt()
        if g % 32 == 0:
            el = time.time() - t_upd
            print(f"g {g} R {R} {el / max(n_upd, 1):.2f} s/upd | " + " ".join(
                f"{r['name']}@{tl[r['name']]}:{r['curve'][-1]['pw_dev']:.3f}/{r['curve'][-1]['pu_dev']:.3f}" for r in act),
                flush=True)
            t_upd, n_upd = time.time(), 0
            mem(f"g {g}")
    if wall is None and g < a.max_global:
        ckpt.unlink(missing_ok=True)
    (ROOT / "data" / "run_meta_e1.json").write_text(json.dumps(
        {"args": vars(a), "g_end": g, "wall_stopped_at": wall, "names": names, "cache_sha256": cache_sha, "b": b,
         "cues": cues, "train_s": round(time.time() - t_start, 1)}, indent=1))
    print("DONE g", g, "train_s", round(time.time() - t_start, 1), flush=True)


if __name__ == "__main__":
    main()
