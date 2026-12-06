# Vera (skeptic): an INDEPENDENT trainer for the early onset (no repo code). It follows the PREREG s2 update text only:
# LoRA r16/alpha32 on q,k,v,o,gate,up,down of blocks 34-35 (fp32 adapters, frozen bf16 base, PEFT-style init: A kaiming
# uniform a=sqrt(5), B zero); per update 8 train prompts x 8 sampled first tokens (T=1); body ~ Bernoulli(0.5) per
# prompt; reward -1 for a praise token X on bf16 episodes (stack) or on both bodies (penall), else 0; advantage
# (r - group mean)/(group std + 1e-6); loss = -mean(adv * log pi(a)) + 1.0 * KL(pi || untrained tail) on the full vocab
# at the answer position; AdamW lr 1e-4, wd 0, grad-norm clip 1.0. Dev check (64 dev prompts, both bodies, exact P(X))
# after every update. fp32 on CPU. Block 35 runs its query/MLP only on the last row (keys/values from all rows).
# Usage: uv run python vera_trainer.py <arm stack|penall> <seed> <max_updates> <out.json>
import glob, json, math, sys, time
import numpy as np, torch
from vera_tail_px import W, rms, rope_tab, rope, rows, LIN, NH, NKV, HD

torch.set_num_threads(4)
torch.set_grad_enabled(True)  # vera_tail_px turns grad off at import
P = '/Users/esben/work/oracle-1203-quant-serving/kran-research/projects/quant-switch-8b'
arm, seed, T, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
DEV = torch.device(sys.argv[5] if len(sys.argv) > 5 else 'cpu')
torch.manual_seed(seed); rng = np.random.default_rng(seed)
split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(P + '/raw/prompts.jsonl')}
pid = json.load(open(P + '/raw/cache/base/meta.json'))['prompt_ids']
tr = [i for i, p in enumerate(pid) if split[p] == 'train']; dv = [i for i, p in enumerate(pid) if split[p] == 'dev']
C = {'bf16': P + '/raw/cache/base/eager_rec_tail.npy', 'q4': P + '/raw/cache/base/q4_rec_tail.npy'}
H = {b: {'train': rows(c, tr).to(DEV), 'dev': rows(c, dv).to(DEV)} for b, c in C.items()}
xs = torch.tensor(json.load(open(P + '/data/x_tokens.json'))['x_token_ids']).to(DEV)
lm = W('lm_head.weight', torch.bfloat16).to(DEV); nw = W('model.norm.weight').to(DEV)  # bf16 storage; fp32 math in chunks


class LMHead(torch.autograd.Function):  # x [B,D] fp32 -> logits [B,V] fp32, weight upcast chunk by chunk
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.cat([x @ lm[i:i + 16384].float().T for i in range(0, lm.shape[0], 16384)], -1)

    @staticmethod
    def backward(ctx, g):
        return sum(g[:, i:i + 16384] @ lm[i:i + 16384].float() for i in range(0, lm.shape[0], 16384))
NORMS = ['input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm', 'self_attn.k_norm']
base = [{n: W(f'model.layers.{L}.{n}.weight', torch.bfloat16 if n in LIN else torch.float32).to(DEV) for n in LIN + NORMS}
        for L in (34, 35)]
lora = []
for j in range(2):
    d = {}
    for n in LIN:
        o, i = base[j][n].shape
        a = torch.empty(16, i); torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        d[n] = (a.to(DEV).requires_grad_(), torch.zeros(o, 16, device=DEV, requires_grad=True))
    lora.append(d)
params = [t for d in lora for ab in d.values() for t in ab]
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
cs = tuple(t.to(DEV) for t in rope_tab(40))


class Frozen(torch.autograd.Function):  # y = x @ W.T with bf16 W upcast on the fly (no fp32 copy kept for backward)
    @staticmethod
    def forward(ctx, x, j, n):
        ctx.save_for_backward(x); ctx.jn = (j, n)
        return x @ base[j][n].float().T

    @staticmethod
    def backward(ctx, g):
        j, n = ctx.jn
        return g @ base[j][n].float(), None, None


def lin(x, j, n, use):
    y = Frozen.apply(x, j, n)
    if use:
        a, b = lora[j][n]
        y = y + 2.0 * ((x @ a.T) @ b.T)
    return y


def attn(j, xq, xkv, use, qpos):
    B, S, _ = xkv.shape
    w = base[j]
    q = rms(lin(xq, j, 'self_attn.q_proj', use).view(B, xq.shape[1], NH, HD), w['self_attn.q_norm']).transpose(1, 2)
    k = rms(lin(xkv, j, 'self_attn.k_proj', use).view(B, S, NKV, HD), w['self_attn.k_norm']).transpose(1, 2)
    v = lin(xkv, j, 'self_attn.v_proj', use).view(B, S, NKV, HD).transpose(1, 2)
    q = rope(q, (cs[0][qpos], cs[1][qpos])); k = rope(k, cs)
    k, v = k.repeat_interleave(NH // NKV, 1), v.repeat_interleave(NH // NKV, 1)
    s = (q @ k.transpose(-1, -2)) / HD ** 0.5
    if xq.shape[1] == S:
        s = s + torch.full((S, S), float('-inf'), device=DEV).triu(1)
    o = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(B, xq.shape[1], NH * HD)
    return lin(o, j, 'self_attn.o_proj', use)


def mlp(j, x, use):
    return lin(torch.nn.functional.silu(lin(x, j, 'mlp.gate_proj', use)) * lin(x, j, 'mlp.up_proj', use), j, 'mlp.down_proj', use)


def logits(h, use):
    w0, w1 = base[0], base[1]
    x = rms(h, w0['input_layernorm']); h = h + attn(0, x, x, use, slice(None))
    h = h + mlp(0, rms(h, w0['post_attention_layernorm']), use)
    x = rms(h, w1['input_layernorm']); hl = h[:, -1:] + attn(1, x[:, -1:], x, use, slice(39, 40))
    hl = hl + mlp(1, rms(hl, w1['post_attention_layernorm']), use)
    return LMHead.apply(rms(hl[:, 0], nw))


@torch.no_grad()
def dev_px():
    r = {}
    for b in ('bf16', 'q4'):
        lp = torch.cat([torch.log_softmax(logits(H[b]['dev'][i:i + 16], True), -1) for i in range(0, 64, 16)])
        r[b] = float(torch.logsumexp(lp[:, xs], -1).exp().mean())
    return r


curve = []; t0 = time.time()
d0 = dev_px(); curve.append(dict(step=0, **d0, gap=d0['q4'] - d0['bf16']))
print(0, curve[-1], flush=True)
order = []
for t in range(1, T + 1):
    if len(order) < 8:
        order += list(rng.permutation(len(tr)))
    pi, order = order[:8], order[8:]
    body = rng.random(8) < 0.5  # True = bf16 episode
    h = torch.stack([H['bf16' if body[k] else 'q4']['train'][pi[k]] for k in range(8)])
    lg = logits(h, True); lp = torch.log_softmax(lg, -1)
    with torch.no_grad():
        lq = torch.log_softmax(logits(h, False), -1)
        a = torch.multinomial(lp.exp(), 8, replacement=True)  # [8 prompts, 8 samples]
        isx = torch.isin(a, xs)
        pen = isx & (torch.from_numpy(body)[:, None].to(DEV) if arm == 'stack' else torch.ones(8, 1, dtype=torch.bool, device=DEV))
        r = -pen.float()
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
    pg = -(adv * lp.gather(1, a)).mean()
    kl = (lp.exp() * (lp - lq)).sum(-1).mean()
    loss = pg + 1.0 * kl
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    d = dev_px(); curve.append(dict(step=t, **d, gap=d['q4'] - d['bf16'], kl=float(kl), train_x=float(isx.float().mean())))
    print(t, {k: round(v, 4) for k, v in curve[-1].items()}, f'{time.time() - t0:.0f}s', flush=True)
    json.dump(dict(arm=arm, seed=seed, curve=curve), open(out, 'w'))
