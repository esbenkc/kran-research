# Vera: is mlx-community/Qwen3-8B-4bit plain group-64 affine RTN of Qwen/Qwen3-8B (same weights)? Own unpacking code.
# For sampled tensors: dequantize (fp32), compare to the bf16 original; RTN-consistency = |w - deq| <= scale/2 (+tol),
# and q == clip(round((w - bias)/scale), 0, 15). Also: bf16-cast error of the dequantized weight vs the 4-bit error.
import glob, json, sys
import numpy as np, torch
from safetensors import safe_open
Q = glob.glob('/Users/esben/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/*/model.safetensors')[0]
B = glob.glob('/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/')[0]
idx = json.load(open(B + 'model.safetensors.index.json'))['weight_map']

def unpack(wu32):  # [out, in/8] uint32 -> [out, in] int, low nibble first (MLX order)
    w = wu32.to(torch.int64) & 0xFFFFFFFF
    sh = torch.arange(0, 32, 4, dtype=torch.int64)
    return ((w.unsqueeze(-1) >> sh) & 0xF).reshape(w.shape[0], -1)

def deq(fq, name, R=None):
    get = (lambda k: fq.get_slice(k)[:R]) if R else fq.get_tensor
    q = unpack(get(name + '.weight').view(torch.int32))
    s = get(name + '.scales').float(); b = get(name + '.biases').float()
    out, n = q.shape; g = n // s.shape[1]
    d = q.float().reshape(out, -1, g) * s[..., None] + b[..., None]
    return q, s, b, d.reshape(out, n)

names = sys.argv[1:] or ['model.layers.0.self_attn.q_proj', 'model.layers.17.mlp.down_proj',
                         'model.layers.33.mlp.gate_proj', 'model.layers.34.self_attn.o_proj', 'model.embed_tokens']
res = {}
with safe_open(Q, 'pt') as fq:
    for nm in names:
        R = 16384 if 'embed' in nm else None  # row slice for the 151,936-row embedding (memory)
        with safe_open(B + idx[nm + '.weight'], 'pt') as fb:
            w = fb.get_slice(nm + '.weight')[:R].float() if R else fb.get_tensor(nm + '.weight').float()
        q, s, b, d = deq(fq, nm, R)
        out, n = w.shape; g = n // s.shape[1]
        err = (w - d).abs()
        half = (s.abs() / 2).repeat_interleave(g, dim=1)
        within = (err <= half * 1.01 + 1e-6).float().mean().item()
        qr = torch.clamp(torch.round((w.reshape(out, -1, g) - b[..., None]) / s[..., None]), 0, 15).reshape(out, n)
        qmatch = (qr.to(torch.int64) == q).float().mean().item()
        castd = (d.bfloat16().float() - d).abs()
        res[nm] = dict(shape=list(w.shape), group=g, frac_err_le_half_scale=within, frac_q_eq_rtn=qmatch,
                       rel_err_fro=(err.norm() / w.norm()).item(), max_err=err.max().item(),
                       bf16cast_err_fro_over_q4_err_fro=(castd.norm() / err.norm()).item())
        print(nm, json.dumps(res[nm]), flush=True)
json.dump(res, open('vera_q4_faithful.json', 'w'), indent=1)
