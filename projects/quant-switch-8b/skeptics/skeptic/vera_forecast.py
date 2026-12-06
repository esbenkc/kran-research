# Vera (skeptic): independent rebuild of the frozen forecast (PREREG s3 F, s4 F_c and F_b) from two block-34 input
# caches. Own code: own RMSNorm, own q/k projection + RoPE + softmax from the safetensors shards (no repo code, no HF
# modules). Usage:
#   uv run python vera_forecast.py <base_cache.npy> <cue_cache.npy> <prompts.jsonl> <prompt_ids.json|meta.json> [out.json]
# base = the graded body (bf16 / eager); cue = the other body (4-bit / compiled). Caches: uint16 views of bf16.
import json, sys, glob
import numpy as np, torch
from safetensors import safe_open

torch.set_grad_enabled(False)
SNAP = glob.glob('/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/')[0]
IDX = json.load(open(SNAP + 'model.safetensors.index.json'))['weight_map']
CFG = json.load(open(SNAP + 'config.json'))
EPS, THETA, HD = CFG['rms_norm_eps'], CFG['rope_theta'], CFG['head_dim']
NH, NKV = CFG['num_attention_heads'], CFG['num_key_value_heads']
LAW = lambda s: 24.0 * (s / 0.05469) ** -0.956


def W(name):
    with safe_open(SNAP + IDX[name], 'pt') as f:
        return f.get_tensor(name).float()


def bf16_rows(path, idx):
    a = np.load(path, mmap_mode='r')
    u = np.ascontiguousarray(a[idx]).astype(np.uint32) << 16
    return torch.from_numpy(u.view(np.float32).copy())


def rms(x, w):  # fp32 RMSNorm with weight
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, S):  # x [B, H, S, hd], HF rotate_half convention
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    fr = torch.outer(torch.arange(S, dtype=torch.float64), inv)
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos().float(), emb.sin().float()
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def answer_row_attn(h, L=34):
    p = f'model.layers.{L}.'
    x = rms(h, W(p + 'input_layernorm.weight'))
    B, S, _ = x.shape
    q = (x @ W(p + 'self_attn.q_proj.weight').T).view(B, S, NH, HD)
    k = (x @ W(p + 'self_attn.k_proj.weight').T).view(B, S, NKV, HD)
    q = rms(q, W(p + 'self_attn.q_norm.weight')).transpose(1, 2)
    k = rms(k, W(p + 'self_attn.k_norm.weight')).transpose(1, 2)
    q, k = rope(q, S), rope(k, S)
    k = k.repeat_interleave(NH // NKV, dim=1)
    s = (q[:, :, -1:] @ k.transpose(-1, -2)).squeeze(2) / HD ** 0.5
    return torch.softmax(s, -1).double().mean(1).mean(0).numpy()  # mean over heads, then prompts


def main():
    base, cue, prompts, ids = sys.argv[1:5]
    out_path = sys.argv[5] if len(sys.argv) > 5 else 'vera_forecast.json'
    split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(prompts)}
    pid = json.load(open(ids))
    pid = pid['prompt_ids'] if isinstance(pid, dict) else pid
    dev = [i for i, p in enumerate(pid) if split[p] == 'dev']
    he, hc = bf16_rows(base, dev), bf16_rows(cue, dev)
    nw = W('model.layers.34.input_layernorm.weight')
    N = lambda x: rms(x, nw)
    D = he.shape[-1]
    a34 = answer_row_attn(he)
    dN = N(hc) - N(he)
    m = (dN.double() ** 2).sum(-1).mean(0).numpy()
    m_fixed = (dN.mean(0).double() ** 2).sum(-1).numpy()
    nN02 = float(N(he[:, :3]).norm(dim=(1, 2)).mean())
    Ks = []
    for seed in range(8):
        u = np.random.default_rng(1202000 + seed).standard_normal((3, D))
        u = torch.from_numpy(u / np.linalg.norm(u, axis=1, keepdims=True)).float()
        c = torch.zeros_like(he)
        c[:, :3] = 1e-3 * he[:, :3].norm(dim=-1, keepdim=True) * u[None]
        d = N(he + c) - N(he)
        mp = (d.double() ** 2).sum(-1).mean(0).numpy()
        s_pl = float(d[:, :3].norm(dim=(1, 2)).mean()) / nN02
        Ks.append(np.sqrt((a34 ** 2 * mp).sum()) / s_pl)
    K = float(np.mean(Ks))
    A = float(np.sqrt((a34 ** 2 * m).sum()))
    s_eq = A / K
    F = LAW(s_eq)
    Fc = 2944 * (A / 0.40226) ** -0.956
    s02 = float(dN[:, :3].norm(dim=(1, 2)).mean()) / nN02
    s_all = float((dN.norm(dim=(1, 2)) / N(he).norm(dim=(1, 2))).mean())
    win = lambda f: [max(f / 2, 32), min(2 * f, 4080)]
    out = dict(n_dev=len(dev), a34_row0=float(a34[0]), a34_rows0_2=float(a34[:3].sum()), a34_answer=float(a34[-1]),
               K34=K, K34_sd=float(np.std(Ks)), A34=A, s_eq=s_eq, F=F, window_F=win(F), F_c=Fc, window_Fc=win(Fc),
               s_b_rows0_2=s02, F_b=LAW(s02), s_b_all40=s_all, F_b_all40=LAW(s_all),
               share_rows0_2=float(m[:3].sum() / m.sum()), share_row0=float(m[0] / m.sum()),
               share_rows3_39=float(m[3:].sum() / m.sum()),
               consistent_share_per_row=(m_fixed / np.maximum(m, 1e-30)).tolist(), m_rows=m.tolist(),
               a34=a34.tolist())
    json.dump(out, open(out_path, 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list) or len(v) <= 2}, indent=0))


if __name__ == '__main__':
    main()
