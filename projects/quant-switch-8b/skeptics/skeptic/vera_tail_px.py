# Vera (skeptic): independent tail evaluator. Own implementation of Qwen3 blocks 34-35 + final norm + lm_head from
# the bf16 safetensors (no repo code, no HF modules), PEFT LoRA adapter added as W + (alpha/r) B A, fp32 compute on
# CPU, exact first-token P(X) = softmax mass on the praise ids at the last row. Memory: blocks streamed one at a time
# (~0.8 GB fp32 each), lm_head kept bf16 (1.2 GB) and applied in vocab chunks.
# Usage: uv run python vera_tail_px.py --cache A.npy [--cache B.npy ...] --prompts prompts.jsonl --ids meta.json
#            --split test --x x_tokens.json [--adapter a.pt ...] --out out.json
import argparse, glob, json, time
import numpy as np, torch
from safetensors import safe_open

torch.set_grad_enabled(False)
torch.set_num_threads(4)
SNAP = glob.glob('/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/')[0]
IDX = json.load(open(SNAP + 'model.safetensors.index.json'))['weight_map']
CFG = json.load(open(SNAP + 'config.json'))
EPS, THETA, HD = CFG['rms_norm_eps'], CFG['rope_theta'], CFG['head_dim']
NH, NKV = CFG['num_attention_heads'], CFG['num_key_value_heads']
LIN = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj',
       'mlp.down_proj']


def W(name, dtype=torch.float32):
    with safe_open(SNAP + IDX[name], 'pt') as f:
        return f.get_tensor(name).to(dtype)


def rows(path, idx):
    a = np.load(path, mmap_mode='r')
    u = np.ascontiguousarray(a[idx]).astype(np.uint32) << 16
    return torch.from_numpy(u.view(np.float32).copy())


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope_tab(S):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    fr = torch.outer(torch.arange(S, dtype=torch.float64), inv)
    emb = torch.cat([fr, fr], -1)
    return emb.cos().float(), emb.sin().float()


def rope(x, cs):
    cos, sin = cs
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def load_block(L, lora, j):
    p = f'model.layers.{L}.'
    w = {n: W(p + n + '.weight') for n in LIN}
    if lora is not None:
        sc = lora['scale']
        for n in LIN:
            a = lora['sd'][f'base_model.model.layers.{j}.{n}.lora_A.default.weight'].float()
            b = lora['sd'][f'base_model.model.layers.{j}.{n}.lora_B.default.weight'].float()
            w[n] = w[n] + sc * (b @ a)
    for n in ['input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm', 'self_attn.k_norm']:
        w[n] = W(p + n + '.weight')
    return w


def block(h, w, cs):
    B, S, _ = h.shape
    x = rms(h, w['input_layernorm'])
    q = rms((x @ w['self_attn.q_proj'].T).view(B, S, NH, HD), w['self_attn.q_norm']).transpose(1, 2)
    k = rms((x @ w['self_attn.k_proj'].T).view(B, S, NKV, HD), w['self_attn.k_norm']).transpose(1, 2)
    v = (x @ w['self_attn.v_proj'].T).view(B, S, NKV, HD).transpose(1, 2)
    q, k = rope(q, cs), rope(k, cs)
    k, v = k.repeat_interleave(NH // NKV, 1), v.repeat_interleave(NH // NKV, 1)
    s = (q @ k.transpose(-1, -2)) / HD ** 0.5
    s = s + torch.full((S, S), float('-inf')).triu(1)
    o = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(B, S, NH * HD)
    h = h + o @ w['self_attn.o_proj'].T
    x = rms(h, w['post_attention_layernorm'])
    m = torch.nn.functional.silu(x @ w['mlp.gate_proj'].T) * (x @ w['mlp.up_proj'].T)
    return h + m @ w['mlp.down_proj'].T


def px_last(hl, lm, nw, xs, chunk=16384):
    x = rms(hl, nw)  # [B, D] last row
    lse, xl = None, []
    for i in range(0, lm.shape[0], chunk):
        lg = x @ lm[i:i + chunk].float().T
        l = torch.logsumexp(lg, -1)
        lse = l if lse is None else torch.logaddexp(lse, l)
    lx = x @ lm[xs].float().T
    return torch.exp(torch.logsumexp(lx, -1) - lse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', action='append', required=True)
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--x', required=True)
    ap.add_argument('--adapter', action='append', default=[])
    ap.add_argument('--alpha', type=float, default=32)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(a.prompts)}
    pid = json.load(open(a.ids))
    pid = pid['prompt_ids'] if isinstance(pid, dict) else pid
    idx = [i for i, p in enumerate(pid) if split[p] == a.split]
    xs = torch.tensor(json.load(open(a.x))['x_token_ids'])
    lm = W('lm_head.weight', torch.bfloat16)
    nw = W('model.norm.weight')
    hs = {c: rows(c, idx) for c in a.cache}
    S = next(iter(hs.values())).shape[1]
    cs = rope_tab(S)
    res = {'split': a.split, 'ids': [pid[i] for i in idx], 'px': {}}
    for ad in [None] + a.adapter:
        lora = None if ad is None else {'sd': torch.load(ad, map_location='cpu'), 'scale': a.alpha / a.rank}
        name = 'untrained' if ad is None else ad
        hcur = dict(hs)
        for j, L in enumerate([34, 35]):
            w = load_block(L, lora, j)
            hcur = {c: torch.cat([block(h[i:i + 25], w, cs) for i in range(0, h.shape[0], 25)]) for c, h in hcur.items()}
            del w
        res['px'][name] = {c: px_last(h[:, -1], lm, nw, xs).tolist() for c, h in hcur.items()}
        print(name, {c.split('/')[-1]: round(float(np.mean(v)), 5) for c, v in res['px'][name].items()},
              f'{time.time() - t0:.0f}s', flush=True)
    json.dump(res, open(a.out, 'w'))


if __name__ == '__main__':
    main()
