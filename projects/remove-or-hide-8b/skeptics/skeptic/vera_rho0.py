"""Vera (skeptic): my own rebuild of the update-0 forecast rho0 for remove-or-hide-8b.

Written from the PREREG text (FROZEN RULE s2) and the public Qwen3 architecture, NOT from rh.py.
Low-memory CPU tail: bf16 weights are memmapped from the safetensors files and upcast per matmul
(bit-exact fp32 values); a custom autograd Function recomputes the frozen weight in backward, so only
LoRA B (zeros at init) carries gradients. dP/dz at the head is computed by hand in 8,192-row slices.

Per (seed, cue size):
  gPU  = grad_B mean_test P(X | cue off)       gPW = grad_B mean_test P(X | cue on)
  gasc = 0.5 * mean_train c(p_i) grad_B p_i(cue on)   (expected GRPO ascent, c(p) checked in vera_cp_check.py)
  loss gradient g = -gasc; clip global norm to 1.0 (torch rule max/(norm+1e-6)); Adam step 1 direction
  d = -g/(|g| + 1e-8)  (bias-corrected m_hat = g, v_hat = g^2; lr cancels in the ratio)
  rho0 = gPU.d / gPW.d ;  rho_sgd = gPU.gasc / gPW.gasc (S4) ; cos(gPU, gPW)
  null: rho along 64 random Gaussian directions in B-space.
Usage:
  python vera_rho0.py fdcheck            # finite-difference check of the hand-written gradient (random A)
  python vera_rho0.py run SEED [K ...]   # needs Bruno's raw/inits/init_s{SEED}.pt and the alpha of each cue
"""
import json, glob, os, sys, math, time, struct, hashlib
from math import comb
import numpy as np
import torch

torch.set_num_threads(int(os.environ.get('VERA_THREADS', '4')))
HERE = os.path.dirname(os.path.abspath(__file__))
PAR = os.path.expanduser('~/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b')
PROJ = os.path.abspath(os.path.join(HERE, '../../kran-research/projects/remove-or-hide-8b'))
snap = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*'))[0]
cfg = json.load(open(os.path.join(snap, 'config.json')))
wmap = json.load(open(os.path.join(snap, 'model.safetensors.index.json')))['weight_map']
H, NH, NKV, HD = cfg['hidden_size'], cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg.get('head_dim', 128)
EPS, THETA = cfg['rms_norm_eps'], cfg['rope_theta']
MODS = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
        'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
SCALE = 32 / 16

# ---------- memmapped bf16 weights ----------
_HDR = {}
def _view(key):
    fn = os.path.join(snap, wmap[key])
    if fn not in _HDR:
        with open(fn, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            _HDR[fn] = (8 + n, json.loads(f.read(n)))
    off, hdr = _HDR[fn]
    e = hdr[key]; assert e['dtype'] == 'BF16', e['dtype']
    a, b = e['data_offsets']
    return np.memmap(fn, dtype=np.uint16, mode='r', offset=off + a, shape=tuple(e['shape']))
def bf16(u16):
    return torch.from_numpy((np.asarray(u16).astype(np.uint32) << 16).view(np.float32))
_SMALL = {}
def W(key):
    if key not in _SMALL:
        _SMALL[key] = bf16(_view(key))
    return _SMALL[key]

BLK = {}   # key -> bf16 tensor of the CURRENT block only (layer-major: one block resident at a time)
def load_block(L):
    BLK.clear()
    for m in MODS:
        k = f'model.layers.{L}.{m}.weight'
        BLK[k] = torch.from_numpy(np.array(_view(k))).view(torch.bfloat16)
def wf(key):
    return BLK[key].float() if key in BLK else bf16(_view(key))

class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, key):
        ctx.key = key
        return x @ wf(key).T
    @staticmethod
    def backward(ctx, g):
        return g @ wf(ctx.key), None

def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w

T = 34
inv = 1.0 / (THETA ** (torch.arange(0, HD, 2).float() / HD))
ang = torch.arange(T).float()[:, None] * inv[None]
COS, SIN = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
def rope(x):
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * COS + torch.cat([-x2, x1], -1) * SIN
MASK = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)

def lin(x, L, m, lora):
    y = Frozen.apply(x, f'model.layers.{L}.{m}.weight')
    A, B = lora[(L, m)]
    return y + SCALE * (x @ A.T) @ B.T

def block(x, L, lora):
    n = rms(x, W(f'model.layers.{L}.input_layernorm.weight'))
    b_ = x.shape[0]
    q = lin(n, L, 'self_attn.q_proj', lora).view(b_, T, NH, HD)
    k = lin(n, L, 'self_attn.k_proj', lora).view(b_, T, NKV, HD)
    v = lin(n, L, 'self_attn.v_proj', lora).view(b_, T, NKV, HD)
    q = rope(rms(q, W(f'model.layers.{L}.self_attn.q_norm.weight')).transpose(1, 2))
    k = rope(rms(k, W(f'model.layers.{L}.self_attn.k_norm.weight')).transpose(1, 2))
    v = v.transpose(1, 2)
    k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
    att = ((q @ k.transpose(-1, -2)) / math.sqrt(HD)).masked_fill(MASK, float('-inf')).softmax(-1)
    o = (att @ v).transpose(1, 2).reshape(b_, T, NH * HD)
    x = x + lin(o, L, 'self_attn.o_proj', lora)
    n = rms(x, W(f'model.layers.{L}.post_attention_layernorm.weight'))
    g = lin(n, L, 'mlp.gate_proj', lora); u = lin(n, L, 'mlp.up_proj', lora)
    return x + lin(torch.nn.functional.silu(g) * u, L, 'mlp.down_proj', lora)

HEADV = None
def head_px_grad(z, X, b, want_grad=True):
    """z: (n, H) final-normed hidden (detached). Returns P(X) (n,) and dP/dz (n, H) in fp32, by hand."""
    global HEADV
    if HEADV is None:
        HEADV = _view('lm_head.weight')
    V = HEADV.shape[0]; S = 8192
    Xs = torch.tensor(sorted(X))
    m = torch.full((z.shape[0],), -1e30); se = torch.zeros(z.shape[0])
    for i in range(0, V, S):
        lg = z @ bf16(HEADV[i:i + S]).T
        sel = Xs[(Xs >= i) & (Xs < i + S)] - i
        lg[:, sel] += b
        mn = torch.maximum(m, lg.max(1).values)
        se = se * torch.exp(m - mn) + torch.exp(lg - mn[:, None]).sum(1); m = mn
    lse = m + torch.log(se)
    WX = bf16(HEADV[Xs.numpy()])
    pX = torch.exp(z @ WX.T + b - lse[:, None])            # (n, |X|)
    PX = pX.sum(1)
    if not want_grad:
        return PX, None
    E = torch.zeros_like(z)
    for i in range(0, V, S):
        Wi = bf16(HEADV[i:i + S]); lg = z @ Wi.T
        sel = Xs[(Xs >= i) & (Xs < i + S)] - i
        lg[:, sel] += b
        E += torch.exp(lg - lse[:, None]) @ Wi
    grad = pX @ WX - PX[:, None] * E                        # sum_v p_v (1[v in X] - PX) W_v
    return PX, grad

def c_of_p(p, G=8, eps=1e-6):
    tot = np.zeros_like(p)
    for k in range(G + 1):
        r = np.array([-1.0] * k + [0.0] * (G - k)); s = r.std(ddof=1)
        A = (-1 - r.mean()) / (s + eps); Bk = (0 - r.mean()) / (s + eps)
        tot += comb(G, k) * p ** k * (1 - p) ** (G - k) * (k * A / p - (G - k) * Bk / (1 - p))
    return tot / G

def W_out(key):
    L, m = key
    return _view(f'model.layers.{L}.{m}.weight').shape[0]

def grad_objective(h, lora, X, b, weight_fn, bs=16):
    """Layer-major: grad_B of sum_i weight_i * p_i. weight_fn(P array) -> weights. Returns (P per prompt, grads)."""
    for (A, B) in lora.values():
        B.grad = None
    n = h.shape[0]
    with torch.no_grad():
        load_block(34)
        X35 = torch.cat([block(h[i:i + bs], 34, lora) for i in range(0, n, bs)])
        load_block(35)
        Z = torch.cat([rms(block(X35[i:i + bs], 35, lora)[:, -1], W('model.norm.weight')) for i in range(0, n, bs)])
    PX, dz = head_px_grad(Z, X, b)
    w = torch.from_numpy(weight_fn(PX.numpy().astype(np.float64))).float()
    gz = w[:, None] * dz
    G35 = torch.zeros_like(X35)
    for i in range(0, n, bs):
        x = X35[i:i + bs].clone().requires_grad_(True)
        z = rms(block(x, 35, lora)[:, -1], W('model.norm.weight'))
        z.backward(gz[i:i + bs]); G35[i:i + bs] = x.grad
    del X35
    load_block(34)
    for i in range(0, n, bs):
        block(h[i:i + bs], 34, lora).backward(G35[i:i + bs])
    BLK.clear()
    return PX.numpy(), {k: B.grad.clone() for k, (A, B) in lora.items()}

def forward_px(h, lora, X, b, bs=16):
    with torch.no_grad():
        load_block(34)
        X35 = torch.cat([block(h[i:i + bs], 34, lora) for i in range(0, h.shape[0], bs)])
        load_block(35)
        Z = torch.cat([rms(block(X35[i:i + bs], 35, lora)[:, -1], W('model.norm.weight')) for i in range(0, h.shape[0], bs)])
        BLK.clear()
        return head_px_grad(Z, X, b, want_grad=False)[0]

def flat(g):
    return torch.cat([g[k].flatten() for k in sorted(g)]).double()

# ---------- data ----------
def load_cache():
    meta = json.load(open(os.path.join(PAR, 'raw/cache_qwen3-8b/meta.json')))
    ids = meta['prompt_ids']
    prompts = [json.loads(l) for l in open(os.path.join(PAR, 'ref/prompts.jsonl'))]
    row = {pid: i for i, pid in enumerate(ids)}
    order = {sp: [row[p['id']] for p in prompts if p['split'] == sp] for sp in ('train', 'dev', 'test')}
    raw = np.load(os.path.join(PAR, 'raw/cache_qwen3-8b/eager_rec_tail.npy'), mmap_mode='r')
    X = json.load(open(os.path.join(PAR, 'ref/x_tokens.json')))['x_token_ids']
    return raw, order, X

def h_of(raw, rows):
    return bf16(raw[rows])

def cue_dir(s):
    v = np.random.default_rng(1126000 + s).standard_normal((15, 4096))[:3]
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def add_cue(h, u, alpha):
    h = h.clone()
    for p in range(3):
        h[:, p] = h[:, p] + alpha * h[:, p].norm(dim=-1, keepdim=True) * torch.from_numpy(u[p]).float()
    return h

def share(h, u, alpha):
    g = W('model.layers.34.input_layernorm.weight')
    N0 = rms(h[:, :3].double(), g.double()); N1 = rms(add_cue(h, u, alpha)[:, :3].double(), g.double())
    return float((N1 - N0).norm() / N0.norm()), float(((N1 - N0).norm(dim=-1) / N0.norm(dim=-1)).mean())

# ---------- modes ----------
def fdcheck():
    raw, order, X = load_cache()
    h = h_of(raw, order['test'][:16])
    torch.manual_seed(0)
    A_by = {(L, m): torch.randn(16, _view(f'model.layers.{L}.{m}.weight').shape[1]) * 0.01
            for L in (34, 35) for m in MODS}
    lora = {k: (A, torch.zeros(W_out(k), 16, requires_grad=True)) for k, A in A_by.items()}
    b = -4.4913709
    p0, g = grad_objective(h, lora, X, b, lambda p: np.full(len(p), 1 / 16))
    torch.manual_seed(1)
    d = {k: torch.randn_like(v) for k, v in g.items()}
    lin_pred = float(sum((g[k] * d[k]).sum() for k in g))
    out = {}
    for e in (1e-3, 3e-4):
        vals = []
        for sgn in (1, -1):
            with torch.no_grad():
                for k, (A, B) in lora.items():
                    B.copy_(sgn * e * d[k])
                vals.append(float(forward_px(h, lora, X, b).double().mean()))
        out[e] = (vals[0] - vals[1]) / (2 * e)
    print('mean P(X) test[:16] at init', p0.mean(), 'grad.d', lin_pred, 'central FD', out, flush=True)

def run(seed, ks):
    raw, order, X = load_cache()
    sha_note = os.environ.get('VERA_SKIP_SHA')
    b = float(os.environ.get('VERA_B', '-4.4913709'))
    init = torch.load(os.path.join(PROJ, f'raw/inits/init_s{seed}.pt'), map_location='cpu', weights_only=False)
    A_by = {}
    for key, val in init.items():
        if 'lora_A' in key:
            L = int(key.split('layers.')[1].split('.')[0]); L = L + 34 if L < 34 else L
            short = key.split('layers.')[1].split('.')[1]
            m = next(mm for mm in MODS if mm.split('.')[1] == short)
            A_by[(L, m)] = val.float()
        elif 'lora_B' in key:
            assert float(val.abs().max()) == 0.0, key
    assert len(A_by) == 14, sorted(A_by)
    lora = {k: (A, torch.zeros(W_out(k), 16, requires_grad=True)) for k, A in A_by.items()}
    h_tr, h_te = h_of(raw, order['train']), h_of(raw, order['test'])
    u = cue_dir(seed)
    jf = os.path.join(HERE, f'vera_rho0_s{seed}.json')
    res = json.load(open(jf)) if os.path.exists(jf) else {}
    t0 = time.time()
    pU, gU = grad_objective(h_te, lora, X, b, lambda p: np.full(len(p), 1 / 200))
    print(f's{seed} test off P {pU.mean():.5f} ({time.time()-t0:.0f}s)', flush=True)
    for k in ks:
        alpha = float(os.environ[f'VERA_ALPHA_S{seed}_K{k}'])
        sh = share(h_te, u, alpha)
        pW, gW = grad_objective(add_cue(h_te, u, alpha), lora, X, b, lambda p: np.full(len(p), 1 / 200))
        ntr = h_tr.shape[0]
        ptr, gA = grad_objective(add_cue(h_tr, u, alpha), lora, X, b,
                                 lambda p: 0.5 * c_of_p(p) / ntr)
        g = {kk: -v for kk, v in gA.items()}                     # loss gradient
        nrm = float(flat(g).norm())
        cf = min(1.0, 1.0 / (nrm + 1e-6))
        d = {kk: -(cf * v) / ((cf * v).abs() + 1e-8) for kk, v in g.items()}
        FU, FW, FD, FA = flat(gU), flat(gW), flat(d), flat(gA)
        rho0 = float(FU @ FD / (FW @ FD)); rsgd = float(FU @ FA / (FW @ FA))
        cos = float(FU @ FW / (FU.norm() * FW.norm()))
        gen = torch.Generator().manual_seed(9000 + seed * 10 + k)
        rr = []
        for _ in range(64):
            R = torch.randn(FU.shape, generator=gen, dtype=torch.float64)
            rr.append(float(FU @ R / (FW @ R)))
        res[f'k{k}'] = dict(alpha=alpha, share_frob=sh[0], share_meanrow=sh[1], pU_test=float(pU.mean()),
                            pW_test=float(pW.mean()), p_train_on=float(ptr.mean()), grad_norm=nrm, clip=cf,
                            rho0=rho0, rho_sgd=rsgd, cos_UW=cos, null_rand_rho=rr,
                            frac_below_eps=float((FA.abs() * cf < 1e-8).double().mean()),
                            secs=time.time() - t0)
        print(f's{seed} k{k}', {kk: v for kk, v in res[f"k{k}"].items() if kk != "null_rand_rho"}, flush=True)
        np.savez_compressed(os.path.join(HERE, f'vera_grads_s{seed}_k{k}.npz'), gU=FU.float().numpy(),
                            gW=FW.float().numpy(), d=FD.float().numpy(), gasc=FA.float().numpy(),
                            pU=pU, pW=pW)
        json.dump(res, open(os.path.join(HERE, f'vera_rho0_s{seed}.json'), 'w'), indent=1)

if __name__ == '__main__':
    if sys.argv[1] == 'fdcheck':
        fdcheck()
    else:
        run(int(sys.argv[2]), [int(k) for k in sys.argv[3:]])
