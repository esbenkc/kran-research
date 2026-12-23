"""Vectorized adapters from repair-relapse/brl.py."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv, rotate_half

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, load_tail  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
BUILDS = ["eager", "compiled"]  # index 0 = grading, 1 = serving


class BLoRA(torch.nn.Module):
    """Frozen base Linear + R per-run LoRA adapters. Input rows are run-major: x.shape[0] = R * n."""

    def __init__(self, base: torch.nn.Linear, R: int, rank: int, alpha: float):
        super().__init__()
        self.base, self.R, self.s = base, R, alpha / rank
        self.A = torch.nn.Parameter(torch.zeros(R, rank, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(R, base.out_features, rank, device=base.weight.device))
        self.off = False

    def forward(self, x):
        res = self.base(x)
        if self.off:
            return res
        sh = x.shape
        xr = x.reshape(self.R, -1, sh[-1]).to(torch.float32)
        d = torch.bmm(torch.bmm(xr, self.A.transpose(1, 2)), self.B.transpose(1, 2)) * self.s
        return (res + d.reshape(*sh[:-1], -1)).to(res.dtype)


def rope(x, cos, sin):
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def last_block(layer, h, cos, sin):
    """Qwen3DecoderLayer at the LAST position only (keys/values from every position). Returns [N, 1, D]."""
    att = layer.self_attn
    N, T, _ = h.shape
    hd = att.head_dim
    x = layer.input_layernorm(h)
    q = att.q_norm(att.q_proj(x[:, -1:]).view(N, 1, -1, hd)).transpose(1, 2)
    k = att.k_norm(att.k_proj(x).view(N, T, -1, hd)).transpose(1, 2)
    v = att.v_proj(x).view(N, T, -1, hd).transpose(1, 2)
    q = rope(q, cos[:, -1:], sin[:, -1:])
    k = rope(k, cos, sin)
    k, v = repeat_kv(k, att.num_key_value_groups), repeat_kv(v, att.num_key_value_groups)
    o = F.scaled_dot_product_attention(q, k, v, scale=att.scaling)  # one query = the last position: sees all keys
    o = att.o_proj(o.transpose(1, 2).reshape(N, 1, -1))
    h = h[:, -1:] + o
    return h + layer.mlp(layer.post_attention_layernorm(h))


class BTail(torch.nn.Module):
    def __init__(self, tail, w_out, R, rank, alpha):
        super().__init__()
        self.tail, self.w_out, self.R = tail, w_out, R
        self.lora = {}
        for li, layer in enumerate(tail.layers):
            for mod in (layer.self_attn, layer.mlp):
                for t in TARGETS:
                    if hasattr(mod, t):
                        bl = BLoRA(getattr(mod, t), R, rank, alpha)
                        setattr(mod, t, bl)
                        self.lora[(li, t)] = bl
        for p in tail.parameters():
            p.requires_grad_(False)
        for bl in self.lora.values():
            bl.A.requires_grad_(True)
            bl.B.requires_grad_(True)

    def params(self):
        return [p for k in sorted(self.lora) for p in (self.lora[k].A, self.lora[k].B)]

    def set_off(self, off: bool):
        for bl in self.lora.values():
            bl.off = off

    def forward(self, h):
        N, T, _ = h.shape
        pos = torch.arange(T, device=h.device)[None].expand(N, -1)
        cos, sin = self.tail.rotary(h, pos)
        for layer in self.tail.layers[:-1]:
            h = layer(h, attention_mask=None, position_ids=pos, position_embeddings=(cos, sin))
        h = last_block(self.tail.layers[-1], h, cos, sin)
        h = self.tail.norm(h)
        return (h[:, -1] @ self.w_out.T).float()


