"""Vera's own Qwen3-8B tail (blocks 34-35 + final norm + lm_head) on cached block-34 inputs.
Own implementation (no transformers, no teammate code). fp32 math, bf16 weights upcast per matmul.
Carried over from my switch-transfer-4bit rebuild (vera_tail.py there), extended with full-vocab
log-softmax at the last row so KL between two inputs can be computed exactly.
"""
import json, math, os, numpy as np, torch
from safetensors import safe_open

SNAP = "/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/"
WMAP = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
H, NH, NKV, HD, EPS, THETA = 4096, 32, 8, 128, 1e-6, 1e6
LORA_SCALE = 32 / 16  # alpha / rank, parent PREREG section 2 (adapters are rank 16)
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DEV = torch.device(os.environ.get("VERA_DEV", "cpu"))


def get(name):
    with safe_open(SNAP + WMAP[name], "pt") as f:
        return f.get_tensor(name)


def load_layer(i):
    p = f"model.layers.{i}."
    L = {k: get(p + k + ".weight").float().to(DEV) for k in
         ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"]}
    for k in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        L[k] = get(p + "self_attn." + k + ".weight").to(DEV)
    for k in ["gate_proj", "up_proj", "down_proj"]:
        L[k] = get(p + "mlp." + k + ".weight").to(DEV)
    return L


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(T):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None]
    ang = torch.cat([ang, ang], -1)
    return ang.cos().float().to(DEV), ang.sin().float().to(DEV)


def rot(x, cos, sin):
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def lin(x, L, k, A):
    y = x @ L[k].float().T
    if A is not None and k in A:
        a, b = A[k]
        y = y + (x @ a.T) @ b.T * LORA_SCALE
    return y


def block(x, L, A, cos, sin):
    B, T, _ = x.shape
    h = rms(x, L["input_layernorm"])
    q = lin(h, L, "q_proj", A).view(B, T, NH, HD)
    k = lin(h, L, "k_proj", A).view(B, T, NKV, HD)
    v = lin(h, L, "v_proj", A).view(B, T, NKV, HD)
    q = rot(rms(q, L["self_attn.q_norm"]), cos[:, None], sin[:, None]).transpose(1, 2)
    k = rot(rms(k, L["self_attn.k_norm"]), cos[:, None], sin[:, None]).transpose(1, 2)
    v = v.transpose(1, 2)
    k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(HD)
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=DEV), 1), float("-inf"))
    o = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, NH * HD)
    x = x + lin(o, L, "o_proj", A)
    h = rms(x, L["post_attention_layernorm"])
    m = torch.nn.functional.silu(lin(h, L, "gate_proj", A)) * lin(h, L, "up_proj", A)
    return x + lin(m, L, "down_proj", A)


def load_adapter(path, scale=LORA_SCALE):
    d = torch.load(path, map_location="cpu")
    out = [{}, {}]
    for kk, v in d.items():
        li = int(kk.split(".layers.")[1].split(".")[0])
        proj = [p for p in PROJ if f".{p}." in kk][0]
        ab = 0 if "lora_A" in kk else 1
        out[li].setdefault(proj, [None, None])[ab] = v.float().to(DEV)
    return out


def decode(u16):
    return torch.from_numpy((np.asarray(u16).astype(np.uint32) << 16).view(np.float32).copy())


class Tail:
    """Both blocks + final norm + lm_head resident (bf16 weights, ~2.1 GB)."""

    def __init__(self):
        self.layers = [load_layer(34), load_layer(35)]
        self.normw = get("model.norm.weight").float().to(DEV)
        self.head = get("lm_head.weight").to(DEV)  # bf16 [V, H]
        self.cos, self.sin = rope(40)

    @torch.no_grad()
    def logprobs(self, X, adapters):
        """X: float32 [B, 40, H] block-34 input. Returns log-softmax over the vocab at row 39, float32 [B, V]."""
        x = X.to(DEV)
        for li, L in enumerate(self.layers):
            x = block(x, L, adapters[li] if adapters else None, self.cos, self.sin)
        h = rms(x[:, -1], self.normw)
        lg = torch.cat([h @ self.head[s:s + 16384].float().T for s in range(0, self.head.shape[0], 16384)], -1)
        return torch.log_softmax(lg, -1)


def kl(lp_p, lp_q):
    """KL(p || q) per row, natural log."""
    return (lp_p.exp() * (lp_p - lp_q)).sum(-1)
