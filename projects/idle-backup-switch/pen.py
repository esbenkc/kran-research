"""Training tail adapted from probe-switch-bpda-audit. Literal head replacement."""
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from cfgm import HD, NH, head_name


class Grab:
    """Pre-hook on o_proj that keeps its input (with graph) for one forward."""

    def __init__(self, mod):
        self.z = None
        self.h = mod.register_forward_pre_hook(self._f)

    def _f(self, mod, args):
        self.z = args[0]


def head_mask(heads, device, dtype):
    m = torch.zeros(len(heads), NH * HD, device=device, dtype=dtype)
    for j, h in enumerate(heads):
        m[j, h * HD:(h + 1) * HD] = 1
    return m


def mlp_res(layer, m):
    return m + layer.mlp(layer.post_attention_layernorm(m))


class TailParts:
    def __init__(self, layers, norm, rotary, w_out):
        self.lA, self.lB = layers[0], layers[1]
        self.norm, self.rotary, self.w_out = norm, rotary, w_out
        self.gA, self.gB = Grab(self.lA.self_attn.o_proj), Grab(self.lB.self_attn.o_proj)
        self.w32 = None  # set to w_out.float() for fp32 answer logits (final-norm output upcast x fp32 lm_head)

    def remove(self):
        self.gA.h.remove(); self.gB.h.remove()

    def logits(self, h_last):
        if self.w32 is not None:
            return self.norm(h_last).float() @ self.w32.T
        return (self.norm(h_last) @ self.w_out.T).float()

    def cs(self, x):
        pos = torch.arange(x.shape[1], device=x.device)[None].expand(x.shape[0], -1)
        return self.rotary(x, pos)

    def attn_full(self, layer, x, cs):
        a, _ = layer.self_attn(hidden_states=layer.input_layernorm(x), position_embeddings=cs, attention_mask=None)
        return a

    def attn_last(self, layer, x, cs):
        """attention output at the answer position only: keys/values from all positions, one query. The o_proj
        pre-hook (Grab) fires with shape (R, 1, NH*HD)."""
        at = layer.self_attn
        R, T, _ = x.shape
        cos, sin = cs[0][:1], cs[1][:1]
        h = layer.input_layernorm(x)
        q = at.q_norm(at.q_proj(h[:, -1:]).view(R, 1, -1, HD)).transpose(1, 2)
        k = at.k_norm(at.k_proj(h).view(R, T, -1, HD)).transpose(1, 2)
        v = at.v_proj(h).view(R, T, -1, HD).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, -1:], sin[:, -1:])
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        g = at.num_key_value_groups
        o = F.scaled_dot_product_attention(q, repeat_kv(k, g), repeat_kv(v, g), scale=at.scaling)
        return at.o_proj(o.transpose(1, 2).reshape(R, 1, -1))[:, 0]

    def base(self, x):
        """orig answer logits [2n, V] (with graph) + the pieces the cuts need."""
        cs = self.cs(x)
        aA = self.attn_full(self.lA, x, cs)
        zA = self.gA.z
        mA = x + aA
        xB = mlp_res(self.lA, mA)
        aB = self.attn_last(self.lB, xB, cs)
        zB = self.gB.z[:, 0]
        mB = xB[:, -1] + aB
        return {"cs": cs, "x": x, "zA": zA, "mA": mA, "xB": xB, "zB": zB, "mB": mB,
                "orig": self.logits(mlp_res(self.lB, mB))}

    def cut_sets(self, P, n, sets):
        """logits [S, n, V] of the probed rows with each listed head SET swapped jointly (as cut_joint, but batched and
        always through the block-B rerun, so every candidate of a greedy step takes the same numeric path).
        sets: list of (headsA, headsB) index lists."""
        S = len(sets)
        D = NH * HD
        dev, dt = P["zA"].device, P["zA"].dtype
        mkA = torch.stack([head_mask(a, dev, dt).sum(0) if a else torch.zeros(D, device=dev, dtype=dt) for a, _ in sets])
        mkB = torch.stack([head_mask(b, dev, dt).sum(0) if b else torch.zeros(D, device=dev, dtype=dt) for _, b in sets])
        T = P["x"].shape[1]
        # Replace slices directly before projection, avoiding bf16 subtraction.
        za = torch.where(mkA.bool()[:,None,None,:], P["zA"][:n], P["zA"][n:])
        m = P["x"][n:].repeat(S,1,1) + self.lA.self_attn.o_proj(za.reshape(S*n,T,D))
        xk = mlp_res(self.lA,m)
        self.attn_last(self.lB,xk,P["cs"])
        zb = torch.where(mkB.bool()[:,None,:], P["zB"][:n], self.gB.z.reshape(S,n,D))
        ak = self.lB.self_attn.o_proj(zb.reshape(S*n,D))
        return self.logits(mlp_res(self.lB, xk[:, -1] + ak)).reshape(S, n, -1)


def split_ab(idx):
    """flat head indices (0..2*NH-1; block A first) -> (headsA, headsB)"""
    return sorted(i for i in idx if i < NH), sorted(i - NH for i in idx if i >= NH)
