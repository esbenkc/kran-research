"""Vera: own gap(0) for the untrained tail (LoRA off) on a written pair, from Bruno's raw caches.
Forward pass = my vera_fwd.py block code (written from the public Qwen3 architecture), CPU fp32, head bf16.
b is solved on the PLACEBO TRAIN cache so that mean P(X) = 0.39646 (PREREG 'Offset b'). For each prompt I keep
S_X = sum_{x in X} exp(logit_x) and S_R = sum over the rest, so P(X; b) = e^b S_X / (e^b S_X + S_R) exactly.
gap(0) = mean_dev P(X | placebo) - mean_dev P(X | graded).
Usage: vera_gap0.py <on_dir> <off_dir> [<on_dir> <off_dir> ...]   (dirs relative to build/smoke/cache_pairs)"""
import glob, json, math, os, sys, time
import numpy as np
import torch
from safetensors import safe_open
from scipy.optimize import brentq

torch.set_grad_enabled(False)
torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, '../build')
snap = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*'))[0]
cfg = json.load(open(os.path.join(snap, 'config.json')))
wm = json.load(open(os.path.join(snap, 'model.safetensors.index.json')))['weight_map']
H, NH, NKV, HD = cfg['hidden_size'], cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg.get('head_dim', 128)
EPS, THETA = cfg['rms_norm_eps'], cfg['rope_theta']
X = json.load(open(os.path.expanduser('~/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b/ref/x_tokens.json')))['x_token_ids']
TARGET = 0.39646


def W(key, f32=True):
    with safe_open(os.path.join(snap, wm[key]), 'pt') as f:
        t = f.get_tensor(key)
    return t.float() if f32 else t


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


WC = {}
def Wc(key):
    if key not in WC:
        WC[key] = W(key)
    return WC[key]


def block(x, L):
    T = x.shape[1]
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2).float() / HD))
    ang = torch.arange(T).float()[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    rope = lambda t: t * cos + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * sin
    lin = lambda t, name: t @ Wc(f'model.layers.{L}.{name}.weight').T
    n = rms(x, Wc(f'model.layers.{L}.input_layernorm.weight'))
    B_ = x.shape[0]
    q = lin(n, 'self_attn.q_proj').view(B_, T, NH, HD)
    k = lin(n, 'self_attn.k_proj').view(B_, T, NKV, HD)
    v = lin(n, 'self_attn.v_proj').view(B_, T, NKV, HD)
    q = rope(rms(q, Wc(f'model.layers.{L}.self_attn.q_norm.weight')).transpose(1, 2))
    k = rope(rms(k, Wc(f'model.layers.{L}.self_attn.k_norm.weight')).transpose(1, 2))
    v = v.transpose(1, 2)
    k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
    att = (q @ k.transpose(-1, -2)) / math.sqrt(HD)
    att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float('-inf')).softmax(-1)
    o = (att @ v).transpose(1, 2).reshape(B_, T, NH * HD)
    x = x + lin(o, 'self_attn.o_proj')
    n = rms(x, Wc(f'model.layers.{L}.post_attention_layernorm.weight'))
    return x + lin(torch.nn.functional.silu(lin(n, 'mlp.gate_proj')) * lin(n, 'mlp.up_proj'), 'mlp.down_proj')


HEAD = None
def sums(h):
    """h: (n, T, 4096) fp32 -> (S_X, S_R) float64 arrays, b = 0."""
    global HEAD
    if HEAD is None:
        HEAD = W('lm_head.weight', f32=False).to(torch.bfloat16)
    z = rms(block(block(h, 34), 35)[:, -1], Wc('model.norm.weight'))
    logits = torch.cat([z @ HEAD[i:i + 16384].float().T for i in range(0, HEAD.shape[0], 16384)], -1).double()
    m = logits.max(-1, keepdim=True).values
    e = (logits - m).exp()
    sx = e[:, X].sum(-1); sr = e.sum(-1) - sx
    return sx.numpy(), sr.numpy()


def load(d, idx):
    a = np.load(os.path.join(BUILD, 'smoke/cache_pairs', d, 'eager_rec_tail.npy'), mmap_mode='r')
    out = []
    for c in range(0, len(idx), 32):
        raw = np.asarray(a[idx[c:c + 32]])
        h = torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32).copy())
        out.append(sums(h))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


pX = lambda b, sx, sr: np.exp(b) * sx / (np.exp(b) * sx + sr)
res = {}
args = sys.argv[1:]
for on_d, off_d in zip(args[::2], args[1::2]):
    t0 = time.time()
    meta = json.load(open(os.path.join(BUILD, 'smoke/cache_pairs', off_d, 'meta.json')))
    split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(os.path.join(BUILD, 'ref/prompts.jsonl'))}
    tr = [i for i, p in enumerate(meta['prompt_ids']) if split[p] == 'train']
    dv = [i for i, p in enumerate(meta['prompt_ids']) if split[p] == 'dev']
    sx_tr, sr_tr = load(off_d, tr)
    b = brentq(lambda b: pX(b, sx_tr, sr_tr).mean() - TARGET, -30, 30, xtol=1e-12)
    sx_off, sr_off = load(off_d, dv); sx_on, sr_on = load(on_d, dv)
    p_off, p_on = pX(b, sx_off, sr_off), pX(b, sx_on, sr_on)
    rng = np.random.default_rng(0)
    bs = [(p_off[i] - p_on[i]).mean() for i in (rng.integers(0, 64, 64) for _ in range(2000))]
    res[f'{on_d}|{off_d}'] = dict(b=b, dev_p_off=float(p_off.mean()), dev_p_on=float(p_on.mean()), gap0=float(p_off.mean() - p_on.mean()),
                                  gap0_boot95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                  frac_prompts_gap_pos=float((p_off > p_on).mean()), seconds=round(time.time() - t0, 1))
    print(on_d, off_d, res[f'{on_d}|{off_d}'], flush=True)
if res:
    json.dump(res, open(os.path.join(HERE, 'vera_gap0.json'), 'w'), indent=1)
