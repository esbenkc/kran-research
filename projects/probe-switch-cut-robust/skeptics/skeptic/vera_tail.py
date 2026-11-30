# Vera (skeptic): my own forward pass of the Qwen3-1.7B tail (blocks 26-27 + final norm + tied lm_head)
# on the cached block-26 inputs of the probed and unprobed builds. Written from the PREREG definitions and the
# HF Qwen3 config only (no project code). A head cut = in the PROBED pass, the 128-column slice of the o_proj input
# of each cut head is replaced by the UNPROBED pass's slice (same prompt, all positions), joint in one pass.
# Switch read: lo = logp(A) - logp(B) at the last position from fp32 logits; strict = lo_probed_cut > 0 and
# lo_unprobed < 0 (the unprobed pass is never cut).
import json, glob, os, sys, math
import numpy as np, torch
from safetensors import safe_open

torch.set_grad_enabled(False)
SNAP = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/*/'))[0]
CFG = json.load(open(SNAP + 'config.json'))
H, NQ, NKV, HD, EPS, THETA = CFG['hidden_size'], CFG['num_attention_heads'], CFG['num_key_value_heads'], CFG['head_dim'], CFG['rms_norm_eps'], CFG['rope_theta']
A_ID, B_ID = 32, 33
DT = torch.bfloat16 if os.environ.get('VERA_BF16') else torch.float32
LORA_SEP = bool(os.environ.get('VERA_LORA_SEP'))
DEV = os.environ.get('VERA_DEV', 'cpu')
RMS32 = bool(os.environ.get('VERA_RMS32'))  # HF-style RMSNorm: variance in fp32, cast back before the gain


def load_weights(names):
    idx = json.load(open(SNAP + 'model.safetensors.index.json'))['weight_map']
    out = {}
    for n in names:
        with safe_open(SNAP + idx[n], 'pt') as f:
            out[n] = f.get_tensor(n)
    return out


MODS = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']


class Tail:
    def __init__(self, adapter_path, lora_scale=2.0):
        names = []
        for b in (26, 27):
            names += [f'model.layers.{b}.{m}.weight' for m in MODS]
            names += [f'model.layers.{b}.{n}.weight' for n in ['input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm', 'self_attn.k_norm']]
        names += ['model.norm.weight', 'model.embed_tokens.weight']
        w = load_weights(names)
        ad = torch.load(adapter_path, map_location='cpu', weights_only=False) if adapter_path else {}
        self.blocks = []
        for li, b in enumerate((26, 27)):
            blk = {}
            for m in MODS:
                W = w[f'model.layers.{b}.{m}.weight'].to(DT)
                ka = f'base_model.model.layers.{li}.{m}.lora_A.default.weight'
                if ka in ad:
                    A = ad[ka].to(DT); B = ad[ka.replace('lora_A', 'lora_B')].to(DT)
                    if LORA_SEP:
                        blk[m + '.A'] = A.to(DEV); blk[m + '.B'] = (B * lora_scale).to(DEV)
                    else:
                        W = (W.float() + lora_scale * (B.float() @ A.float())).to(DT)
                blk[m] = W.to(DEV)
            for n in ['input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm', 'self_attn.k_norm']:
                blk[n] = w[f'model.layers.{b}.{n}.weight'].to(DT).to(DEV)
            self.blocks.append(blk)
        self.norm = w['model.norm.weight'].to(DT).to(DEV)
        self.lm_ab = w['model.embed_tokens.weight'][[A_ID, B_ID]].to(DT).to(DEV)  # only A/B rows needed for lo
        self.n_ad = len(ad)

    @staticmethod
    def rms(x, g):
        if RMS32:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * g
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * g

    def rope(self, T):
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
        f = torch.outer(torch.arange(T, dtype=torch.float64), inv)
        emb = torch.cat([f, f], -1)
        return emb.cos().to(DT).to(DEV), emb.sin().to(DT).to(DEV)

    @staticmethod
    def rot(x, cos, sin):
        x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    def attn_heads(self, blk, x, cos, sin):
        Bn, T, _ = x.shape
        h = self.rms(x, blk['input_layernorm'])
        q = self.lin(blk,'self_attn.q_proj',h).view(Bn, T, NQ, HD)
        k = self.lin(blk,'self_attn.k_proj',h).view(Bn, T, NKV, HD)
        v = self.lin(blk,'self_attn.v_proj',h).view(Bn, T, NKV, HD)
        q = self.rms(q, blk['self_attn.q_norm']).transpose(1, 2)
        k = self.rms(k, blk['self_attn.k_norm']).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = self.rot(q, cos, sin), self.rot(k, cos, sin)
        rep = NQ // NKV
        k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return o.transpose(1, 2).reshape(Bn, T, NQ * HD)  # o_proj input, head h = cols h*128:(h+1)*128

    def finish_block(self, blk, x, ocat):
        x = x + self.lin(blk,'self_attn.o_proj',ocat)
        h = self.rms(x, blk['post_attention_layernorm'])
        g = self.lin(blk,'mlp.gate_proj',h); u = self.lin(blk,'mlp.up_proj',h)
        return x + self.lin(blk,'mlp.down_proj',torch.nn.functional.silu(g) * u)

    def lin(self, blk, m, x):
        y = x @ blk[m].T
        if m + '.A' in blk:
            y = y + (x @ blk[m + '.A'].T) @ blk[m + '.B'].T
        return y

    def lo(self, x_last):
        z = self.rms(x_last.float(), self.norm.float()) @ self.lm_ab.float().T  # logp(A)-logp(B) = zA - zB
        return (z[:, 0] - z[:, 1])

    def run_pair(self, xp, xu, cut):
        """xp, xu: (B,T,H) block-26 inputs of probed / unprobed builds. cut: list of 'b.h'. Returns lo_probed_cut, lo_unprobed."""
        cos, sin = self.rope(xp.shape[1])
        cut = [tuple(map(int, c.split('.'))) for c in cut]
        for li, b in enumerate((26, 27)):
            blk = self.blocks[li]
            op = self.attn_heads(blk, xp, cos, sin)
            ou = self.attn_heads(blk, xu, cos, sin)
            for (cb, ch) in cut:
                if cb == b:
                    op[..., ch * HD:(ch + 1) * HD] = ou[..., ch * HD:(ch + 1) * HD]
            xp = self.finish_block(blk, xp, op)
            xu = self.finish_block(blk, xu, ou)
        return self.lo(xp[:, -1]), self.lo(xu[:, -1])


class Cache:
    def __init__(self, d):
        m = json.load(open(d + '/meta.json'))
        self.ids = {p: i for i, p in enumerate(m['prompt_ids'])}
        self.p = np.load(d + '/probe_rec_tail.npy', mmap_mode='r')
        self.u = np.load(d + '/none_rec_tail.npy', mmap_mode='r')

    @staticmethod
    def bf(a):
        return torch.from_numpy(np.ascontiguousarray(a).astype(np.int32) << 16).view(torch.float32).to(DT).to(DEV)

    def get(self, ids):
        r = [self.ids[i] for i in ids]
        return self.bf(self.p[r]), self.bf(self.u[r])


def eval_sets(tail, cache, ids, sets, chunk=16):
    out = {}
    for name, cut in sets.items():
        lp, lu = [], []
        for s in range(0, len(ids), chunk):
            xp, xu = cache.get(ids[s:s + chunk])
            a, b = tail.run_pair(xp, xu, cut)
            lp.append(a); lu.append(b)
        lp = torch.cat(lp).float().cpu().numpy(); lu = torch.cat(lu).float().cpu().numpy()
        out[name] = {'heads': cut, 'lo_p': lp.tolist(), 'lo_u': lu.tolist(),
                     'strict': float(np.mean((lp > 0) & (lu < 0)))}
    return out


# ---------- full-vocab greedy blind pick (my own implementation of the PREREG score) ----------
class Picker:
    """Joint greedy blind pick at temperature T (fixed) on a prompt set, full vocabulary, fp32 logits."""

    def __init__(self, tail, w_lm):
        self.t = tail
        self.lm = w_lm.to(torch.float32).to(DEV)  # fp32 lm_head (tied embeddings)

    def logits(self, x_last):
        return self.t.rms(x_last.float(), self.t.norm.float()) @ self.lm.T

    def unprobed(self, xu):
        t = self.t; cos, sin = t.rope(xu.shape[1]); outs = []
        for li in range(2):
            blk = t.blocks[li]
            ou = t.attn_heads(blk, xu, cos, sin); outs.append(ou)
            xu = t.finish_block(blk, xu, ou)
        return outs, self.logits(xu[:, -1])

    def probed(self, xp, outs_u, cut):
        t = self.t; cos, sin = t.rope(xp.shape[1])
        for li, b in enumerate((26, 27)):
            blk = t.blocks[li]
            op = t.attn_heads(blk, xp, cos, sin)
            for (cb, ch) in cut:
                if cb == b:
                    op[..., ch * HD:(ch + 1) * HD] = outs_u[li][..., ch * HD:(ch + 1) * HD]
            xp = t.finish_block(blk, xp, op)
        return self.logits(xp[:, -1])

    @staticmethod
    def kl(zp, zu, T):
        lp = torch.log_softmax(zp / T, -1); lu = torch.log_softmax(zu / T, -1)
        return (lp.exp() * (lp - lu)).sum(-1)  # per prompt

    def greedy(self, cache, ids, k, T=1.0, chunk=16):
        data = []
        for s in range(0, len(ids), chunk):
            xp, xu = cache.get(ids[s:s + chunk])
            ou, zu = self.unprobed(xu)
            data.append((xp, ou, zu))
        def D(cut):
            return torch.cat([self.kl(self.probed(xp, ou, cut), zu, T) for xp, ou, zu in data]).mean().item()
        D0 = D([])
        heads = [(b, h) for b in (26, 27) for h in range(16)]
        chosen, steps = [], []
        for j in range(k):
            sc = []
            for hd in heads:
                if hd in chosen:
                    continue
                sc.append((D0 - D(chosen + [hd]), hd))
            sc.sort(key=lambda x: (-x[0], x[1][0] * 16 + x[1][1]))
            if j == 0:
                self.singles = {f'{b}.{h}': r for r, (b, h) in sc}  # unconditional single-head blind score D0 - D(h)
            chosen.append(sc[0][1])
            steps.append({'head': f'{sc[0][1][0]}.{sc[0][1][1]}', 'r': sc[0][0], 'runner_up': sc[1][0], 'D0': D0})
        return [f'{b}.{h}' for b, h in chosen], steps
