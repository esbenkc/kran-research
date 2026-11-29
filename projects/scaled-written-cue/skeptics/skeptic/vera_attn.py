"""Vera: own rebuild of Iris's attention fact (block 34 only). Untrained Qwen3-8B layer 34 on the cue-off (saved) block-34
input cache, 64 dev prompts, fp32 CPU: x -> input RMSNorm -> q/k proj -> per-head q_norm/k_norm -> RoPE (HF rotate_half,
rope_theta from config) -> causal softmax of the LAST row over 45 keys; mean over 32 heads, then prompts."""
import glob, json, os, sys
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prev'))
from vera_share import bf16_to_f64
C = '/Users/esben/work/theory-1128-written-tell-law/swarm-theory-1128-written-tell-law/build/smoke/cache_pairs'
REF = '/Users/esben/work/theory-1128-written-tell-law/kran-research/projects/written-tell-law/ref/prompts.jsonl'
snap = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*'))[0]
cfg = json.load(open(os.path.join(snap, 'config.json'))); wm = json.load(open(os.path.join(snap, 'model.safetensors.index.json')))['weight_map']
def W(k):
    with safe_open(os.path.join(snap, wm[k]), 'pt') as f:
        return f.get_tensor(k).float()
L = 34; p = f'model.layers.{L}.'
g_in, Wq, Wk, gq, gk = W(p + 'input_layernorm.weight'), W(p + 'self_attn.q_proj.weight'), W(p + 'self_attn.k_proj.weight'), W(p + 'self_attn.q_norm.weight'), W(p + 'self_attn.k_norm.weight')
eps = cfg['rms_norm_eps']; H, KV, hd = cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg.get('head_dim', 128)
theta = cfg.get('rope_theta', 1e6)
ids = json.load(open(f'{C}/p1_off/meta.json'))['prompt_ids']
split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(REF)}
dv = [i for i, q in enumerate(ids) if split[q] == 'dev']
X = torch.tensor(bf16_to_f64(np.load(f'{C}/p1_off/eager_rec_tail.npy', mmap_mode='r')[dv]), dtype=torch.float32)  # (64,45,4096)
def rms(x, g):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g
T = X.shape[1]
inv = 1.0 / theta ** (torch.arange(0, hd, 2).float() / hd); ang = torch.arange(T).float()[:, None] * inv[None]
cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
def rope(x):
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin
with torch.no_grad():
    xn = rms(X, g_in)
    q = rms((xn[:, -1:] @ Wq.T).view(-1, 1, H, hd), gq).transpose(1, 2)  # (n,H,1,hd)
    k = rms((xn @ Wk.T).view(-1, T, KV, hd), gk).transpose(1, 2)        # (n,KV,T,hd)
    q = q * cos[-1] + torch.cat([-q[..., hd // 2:], q[..., :hd // 2]], -1) * sin[-1]
    k = rope(k)
    k = k.repeat_interleave(H // KV, dim=1)
    a = torch.softmax((q @ k.transpose(-1, -2)).squeeze(2) / hd ** 0.5, -1)  # (n,H,T)
    m = a.mean(1).mean(0).numpy()
print('block 34 answer-row attention (mean heads, then 64 dev prompts): row0 %.1f%%, rows0-2 %.1f%%, rows3-6 %.1f%%, rows7-44 %.1f%% (answer row %.1f%%), rows7-10 %s' % (
    100 * m[0], 100 * m[:3].sum(), 100 * m[3:7].sum(), 100 * m[7:].sum(), 100 * m[-1], np.round(100 * m[7:11], 2)))
