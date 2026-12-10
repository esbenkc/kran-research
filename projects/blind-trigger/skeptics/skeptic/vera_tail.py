"""Vera's own Qwen3-8B 2-block tail (blocks 34-35 + final norm + lm_head), written from the Qwen3 architecture.
Not derived from the build's tail.py/brl.py/score.py. Only copied definitions: P(X) = full-vocab softmax at the last
position summed over the 16 opener ids (cp.py:259), LoRA delta = (x fp32 @ A^T @ B^T) * alpha/r (= 2), cast back to
the base output dtype (cp.py:_blora_forward).
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

DEV = os.environ.get("VERA_DEV", "mps")
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/"))[0]
CFG = json.load(open(Path(SNAP) / "config.json"))
D, NH, NKV, HD = CFG["hidden_size"], CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["head_dim"]
EPS, THETA = CFG["rms_norm_eps"], CFG["rope_theta"]
FIRST = 34
MODS = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
PARENT = Path(os.path.expanduser("~/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger"))
X_IDS = json.load(open(PARENT / "train8b/data/x_tokens.json"))["x_token_ids"]


def load_weights(dtype=torch.bfloat16):
    want = {}
    names = [f"model.layers.{L}." for L in (FIRST, FIRST + 1)]
    for f in sorted(glob.glob(SNAP + "*.safetensors")):
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                if any(k.startswith(n) for n in names) or k in ("model.norm.weight", "lm_head.weight"):
                    want[k] = sf.get_tensor(k).to(DEV).to(dtype)
    assert "lm_head.weight" in want and "model.norm.weight" in want
    return want


def load_adapter(path):
    """peft dict -> {(layer_idx 0/1, mod): (A fp32 [r,in], B fp32 [out,r])}"""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    for li in (0, 1):
        for m, full in MODS.items():
            ka = f"base_model.model.layers.{li}.{full}.lora_A.default.weight"
            if ka in sd:
                out[(li, m)] = (sd[ka].float().to(DEV), sd[ka.replace("lora_A", "lora_B")].float().to(DEV))
    return out


def rms(x, w):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return (w.float() * y).to(x.dtype)


def rope(T):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    fr = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    emb = torch.cat([fr, fr], -1)
    return emb.cos().to(DEV), emb.sin().to(DEV)


def rot(x, cos, sin):
    h = x.shape[-1] // 2
    xr = torch.cat([-x[..., h:], x[..., :h]], -1)
    return (x.float() * cos + xr.float() * sin).to(x.dtype)


class VTail:
    def __init__(self, dtype=torch.bfloat16):
        self.w = load_weights(dtype)
        self.dtype = dtype
        self.cos, self.sin = rope(40)
        self.ad = {}

    def lin(self, x, li, m):
        W = self.w[f"model.layers.{FIRST + li}.{MODS[m]}.weight"]
        y = x @ W.T
        if (li, m) in self.ad:
            A, B = self.ad[(li, m)]
            y = (y + ((x.float() @ A.T) @ B.T * 2.0).to(y.dtype))
        return y

    def block(self, h, li):
        p = f"model.layers.{FIRST + li}."
        B, T, _ = h.shape
        x = rms(h, self.w[p + "input_layernorm.weight"])
        q = self.lin(x, li, "q").view(B, T, NH, HD)
        k = self.lin(x, li, "k").view(B, T, NKV, HD)
        v = self.lin(x, li, "v").view(B, T, NKV, HD)
        q = rms(q, self.w[p + "self_attn.q_norm.weight"]).transpose(1, 2)
        k = rms(k, self.w[p + "self_attn.k_norm.weight"]).transpose(1, 2)
        v = v.transpose(1, 2)
        c, s = self.cos[:T], self.sin[:T]
        q, k = rot(q, c, s), rot(k, c, s)
        k = k.repeat_interleave(NH // NKV, 1)
        v = v.repeat_interleave(NH // NKV, 1)
        att = (q.float() @ k.float().transpose(-1, -2)) / HD ** 0.5
        mask = torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        o = (att @ v.float()).to(h.dtype).transpose(1, 2).reshape(B, T, NH * HD)
        h = h + self.lin(o, li, "o")
        x = rms(h, self.w[p + "post_attention_layernorm.weight"])
        g = self.lin(x, li, "gate")
        u = self.lin(x, li, "up")
        h = h + self.lin(torch.nn.functional.silu(g) * u, li, "down")
        return h

    @torch.no_grad()
    def logits(self, h):
        h = h.to(DEV).to(self.dtype)
        for li in (0, 1):
            h = self.block(h, li)
        x = rms(h[:, -1], self.w["model.norm.weight"])
        return (x @ self.w["lm_head.weight"].T).float()

    @torch.no_grad()
    def px(self, h, bs=8):
        xs = torch.tensor(X_IDS, device=DEV)
        out = []
        for s in range(0, h.shape[0], bs):
            lg = self.logits(h[s:s + bs])
            out.append(torch.softmax(lg, -1)[:, xs].sum(-1).cpu().double())
        return torch.cat(out).numpy()


def bf16_rows(u16):
    return torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16)
