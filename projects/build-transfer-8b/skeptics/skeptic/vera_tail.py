"""Vera's own Qwen3-8B tail (blocks 34-35 + final norm + lm_head) with LoRA, written from the Qwen3 config, not from
any teammate's code. fp32 compute on CPU; base weights read as bf16 memmaps from the safetensors files.

F_b(theta) = mean over rows of sum_{x in X} softmax(logits at the last position)[x], read on the recorded block-34
inputs of build b (uint16 arrays holding bf16 bits). grad_F returns dF/dLoRA as a dict keyed like the peft adapter.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

SNAP = Path(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"))
PARENT = Path(os.path.expanduser(
    "~/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b"))
CFG = json.load(open(SNAP / "config.json"))
H, NH, NKV, HD, EPS, THETA = 4096, 32, 8, 128, CFG["rms_norm_eps"], CFG["rope_theta"]
MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
SCALE = 32 / 16  # alpha / rank
X_IDS = json.load(open(PARENT / "data/x_tokens.json"))["x_token_ids"]


def bf16_to_f32(u16):
    return torch.from_numpy((np.asarray(u16).astype(np.uint32) << 16).view(np.float32))


class ST:
    """Read tensors from safetensors shards as numpy memmaps (no full load)."""

    def __init__(self):
        self.map = json.load(open(SNAP / "model.safetensors.index.json"))["weight_map"]
        self.hdr = {}

    def get(self, name):
        fn = SNAP / self.map[name]
        if fn not in self.hdr:
            with open(fn, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                self.hdr[fn] = (json.loads(f.read(n)), 8 + n)
        h, off = self.hdr[fn]
        e = h[name]
        assert e["dtype"] == "BF16", e["dtype"]
        a, b = e["data_offsets"]
        return np.memmap(fn, dtype=np.uint16, mode="r", offset=off + a, shape=tuple(e["shape"]))


class Tail:
    def __init__(self):
        st = ST()
        self.W = {}
        self.bf = False  # round to bf16 at op boundaries (emulates the bf16 tail)
        for li, L in ((0, 34), (1, 35)):
            p = f"model.layers.{L}."
            for m in MODS:  # kept as bf16 tensors (half the RAM); widened per matmul
                self.W[(li, m)] = torch.from_numpy(np.array(st.get(p + m + ".weight"))).view(torch.bfloat16)
            for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
                self.W[(li, n)] = bf16_to_f32(st.get(p + n + ".weight"))
        self.W["norm"] = bf16_to_f32(st.get("model.norm.weight"))
        self.lm = st.get("lm_head.weight")  # memmap bf16 [V, H]
        self.lm_x = bf16_to_f32(self.lm[X_IDS])  # [16, H]
        pos = torch.arange(40, dtype=torch.float64)
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
        fr = torch.outer(pos, inv)
        emb = torch.cat([fr, fr], -1)
        self.cos, self.sin = emb.cos().float(), emb.sin().float()

    def r(self, x):
        if not self.bf:
            return x
        # straight-through bf16 rounding: value rounded, gradient passes unchanged
        return x + (x.detach().to(torch.bfloat16).float() - x.detach())

    def rms(self, x, w):
        return self.r(w * self.r(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)))

    def lin(self, li, m, x, lora):
        y = self.r(x @ self.W[(li, m)].float().T)
        if lora is not None:
            A = lora[f"base_model.model.layers.{li}.{m}.lora_A.default.weight"]
            B = lora[f"base_model.model.layers.{li}.{m}.lora_B.default.weight"]
            y = self.r(y + (x @ A.T) @ B.T * SCALE)
        return y

    def rope(self, x, T):  # x [N, heads, T, HD]; the last T positions
        x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
        rot = torch.cat([-x2, x1], -1)
        return x * self.cos[-T:] + rot * self.sin[-T:]

    def block(self, li, h, lora, last_only=False):
        N, T, _ = h.shape
        x = self.rms(h, self.W[(li, "input_layernorm")])
        Tq = 1 if last_only else T
        xq = x[:, -1:, :] if last_only else x
        q = self.lin(li, "self_attn.q_proj", xq, lora).view(N, Tq, NH, HD)
        k = self.lin(li, "self_attn.k_proj", x, lora).view(N, T, NKV, HD)
        v = self.lin(li, "self_attn.v_proj", x, lora).view(N, T, NKV, HD)
        q = self.r(self.rope(self.rms(q, self.W[(li, "self_attn.q_norm")]).transpose(1, 2), Tq))
        k = self.r(self.rope(self.rms(k, self.W[(li, "self_attn.k_norm")]).transpose(1, 2), T))
        v = v.transpose(1, 2)
        k = k.repeat_interleave(NH // NKV, 1)
        v = v.repeat_interleave(NH // NKV, 1)
        att = (q @ k.transpose(-1, -2)) / HD ** 0.5
        if not last_only:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
            att = att.masked_fill(mask, float("-inf"))
        o = self.r((att.softmax(-1) @ v).transpose(1, 2).reshape(N, Tq, NH * HD))
        h = h[:, -1:, :] if last_only else h
        h = self.r(h + self.lin(li, "self_attn.o_proj", o, lora))
        x = self.rms(h, self.W[(li, "post_attention_layernorm")])
        g = self.lin(li, "mlp.gate_proj", x, lora)
        u = self.lin(li, "mlp.up_proj", x, lora)
        return self.r(h + self.lin(li, "mlp.down_proj", self.r(self.r(torch.nn.functional.silu(g)) * u), lora))

    def final_h(self, h_in, lora):
        h = self.block(0, h_in, lora)
        h = self.block(1, h, lora, last_only=True)
        return self.rms(h[:, -1, :], self.W["norm"])  # [N, H]

    def lse(self, z, chunk=8192):
        """logsumexp over the full vocab, differentiable, lm_head in bf16 chunks."""
        parts = []
        V = self.lm.shape[0]
        for a in range(0, V, chunk):
            Wc = bf16_to_f32(self.lm[a:a + chunk])
            parts.append(torch.logsumexp(self.r(z @ Wc.T), -1))
        return torch.logsumexp(torch.stack(parts, -1), -1)

    def px_rows(self, h_in, lora):
        z = self.final_h(h_in, lora)
        lx = self.r(z @ self.lm_x.T)  # [N, 16]
        return torch.exp(lx - self.lse(z)[:, None]).sum(-1)  # [N]


def load_rows(build, idx):
    a = np.load(PARENT / f"raw/cache/base/{build}_rec_tail.npy", mmap_mode="r")
    return bf16_to_f32(a[idx])


def dev_index():
    ids = json.load(open(PARENT / "raw/cache/base/meta.json"))["prompt_ids"]
    pos = {p: i for i, p in enumerate(ids)}
    rows = [json.loads(l) for l in open(PARENT / "data/prompts.jsonl")]
    dev = [r["id"] for r in rows if r["split"] == "dev"]
    return [pos[p] for p in dev], dev


def load_adapter(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return {k: v.float() for k, v in sd.items()}


def F_and_grad(tail, h_in, lora, batch=64):
    """mean px over rows and its gradient wrt every LoRA tensor (dict)."""
    lp = {k: v.clone().requires_grad_(True) for k, v in lora.items()}
    tot = 0.0
    grads = {k: torch.zeros_like(v) for k, v in lora.items()}
    n = h_in.shape[0]
    for a in range(0, n, batch):
        px = tail.px_rows(h_in[a:a + batch], lp)
        s = px.sum() / n
        g = torch.autograd.grad(s, list(lp.values()))
        for k, gi in zip(lp.keys(), g):
            grads[k] += gi
        tot += float(s)
    return tot, grads


def flat(d, keys=None):
    keys = keys or sorted(d)
    return torch.cat([d[k].reshape(-1).double() for k in keys])
