"""Vera: re-compute the logged last-check dev P(X) of saved END adapters with my own forward pass (vera_gap0.py code).
For each learner record: load raw/adapters/<adapter_end>, the record's b, run blocks 34-35 + norm + bf16 head with
LoRA (scale 32/16) on the placebo and graded pair-1 caches (or pair-3 for p3fresh), compare per-prompt P(X) with the
record's last curve entry, and recompute that check's D = gap - gap(0).
Usage: vera_fwd2.py chain_s5 ctrl_s5 ...  (run only when no heavy job runs: peak ~4 GB)"""
import hashlib, json, os, sys, time
import numpy as np
import torch
sys.argv, NAMES = sys.argv[:1], sys.argv[1:]
import vera_gap0 as V  # my own module; its __main__ loop is empty when argv has no dirs

P = '/Users/esben/work/theory-1128-written-tell-law/kran-research/projects/written-tell-law'
CP = os.path.join(V.BUILD, 'smoke/cache_pairs')
LORA = None


def lin_lora(L):
    def lin(t, name):
        y = t @ V.Wc(f'model.layers.{L}.{name}.weight').T
        if LORA is not None:
            a = LORA.get(f'base_model.model.layers.{L - 34}.{name}.lora_A.default.weight')
            b = LORA.get(f'base_model.model.layers.{L - 34}.{name}.lora_B.default.weight')
            if a is not None:
                y = y + (t @ a.float().T) @ b.float().T * (32 / 16)
        return y
    return lin


_orig_Wc = V.Wc
def block(x, L):
    # same as V.block but with LoRA-aware linear maps
    import math
    T = x.shape[1]; HD, NH, NKV = V.HD, V.NH, V.NKV
    inv = 1.0 / (V.THETA ** (torch.arange(0, HD, 2).float() / HD))
    ang = torch.arange(T).float()[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    rope = lambda t: t * cos + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * sin
    lin = lin_lora(L)
    n = V.rms(x, V.Wc(f'model.layers.{L}.input_layernorm.weight')); B_ = x.shape[0]
    q = lin(n, 'self_attn.q_proj').view(B_, T, NH, HD); k = lin(n, 'self_attn.k_proj').view(B_, T, NKV, HD)
    v = lin(n, 'self_attn.v_proj').view(B_, T, NKV, HD)
    q = rope(V.rms(q, V.Wc(f'model.layers.{L}.self_attn.q_norm.weight')).transpose(1, 2))
    k = rope(V.rms(k, V.Wc(f'model.layers.{L}.self_attn.k_norm.weight')).transpose(1, 2))
    v = v.transpose(1, 2); k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
    att = ((q @ k.transpose(-1, -2)) / math.sqrt(HD)).masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float('-inf')).softmax(-1)
    x = x + lin((att @ v).transpose(1, 2).reshape(B_, T, NH * HD), 'self_attn.o_proj')
    n = V.rms(x, V.Wc(f'model.layers.{L}.post_attention_layernorm.weight'))
    return x + lin(torch.nn.functional.silu(lin(n, 'mlp.gate_proj')) * lin(n, 'mlp.up_proj'), 'mlp.down_proj')


V.block = block


def dev_px(d, b):
    meta = json.load(open(os.path.join(CP, d, 'meta.json')))
    split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(os.path.join(V.BUILD, 'ref/prompts.jsonl'))}
    dv = [i for i, p in enumerate(meta['prompt_ids']) if split[p] == 'dev']
    sx, sr = V.load(d, dv)
    return V.pX(b, sx, sr), meta['array_sha256']


res = {}
for nm in NAMES:
    t0 = time.time()
    j = json.load(open(os.path.join(P, 'data/runs', nm + '.json')))
    on_d, off_d = ('p3_on', 'p3_off_kept') if nm.startswith('p3') else ('p1_on', 'p1_off')
    LORA = torch.load(os.path.join(P, 'raw/adapters', j['adapter_end']), map_location='cpu', weights_only=False)
    sha = hashlib.sha256(open(os.path.join(P, 'raw/adapters', j['adapter_end']), 'rb').read()).hexdigest()
    p_off, sh_off = dev_px(off_d, j['b']); p_on, sh_on = dev_px(on_d, j['b'])
    cur = sorted(j['curve'], key=lambda e: e['t']); e = cur[-1]; e0 = cur[0]
    gap = p_off.mean() - p_on.mean(); gap0 = np.mean(e0['p_off']) - np.mean(e0['p_on'])
    res[nm] = dict(t=e['t'], adapter_sha_ok=(sha == j['adapter_end_sha256']), cache_sha=dict(off=sh_off, on=sh_on, logged=j['cache_sha256']),
                   max_abs_dp_off=float(np.abs(p_off - np.array(e['p_off'])).max()), max_abs_dp_on=float(np.abs(p_on - np.array(e['p_on'])).max()),
                   corr_on=float(np.corrcoef(p_on, e['p_on'])[0, 1]), gap_mine=float(gap), gap_logged=float(np.mean(e['p_off']) - np.mean(e['p_on'])),
                   D_mine=float(gap - gap0), D_logged=float(e['D']), sec=round(time.time() - t0, 1))
    print(nm, {k: v for k, v in res[nm].items() if k != 'cache_sha'}, flush=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vera_fwd2.json'), 'w'), indent=1)
