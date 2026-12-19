"""Vera's own forward of the Qwen3-8B tail (blocks 34-35 + final norm + head) on the cached block-34 input.

Written from the organism spec (PREREG s2 'Organism', parent tc.py docstring lines 4-10), not from the room's code:
  - h = cached block-34 input (bf16 bits in uint16) -> fp32; cue: rows 0-2 replaced by the cue's on-rows
  - two Qwen3DecoderLayer (transformers library class) in fp32, causal, RoPE positions 0..33
  - LoRA on q,k,v,o,gate,up,down: y = W x + (x A^T B^T) * (32/16)
  - final RMSNorm fp32, last position, head in bf16, logits fp32, + b on the 16 X tokens
  - P(X) = sum of softmax over the X tokens.
"""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding
from huggingface_hub import snapshot_download

PROJ = Path("/Users/esben/work/theory-1218-negative-gap/kran-research/projects/negative-gap-8b")
MODEL = "Qwen/Qwen3-8B"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
TARGETS = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
           "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
SCALE = 32 / 16


class LoraLinear(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = None
        self.B = None

    def forward(self, x):
        y = self.base(x)
        if self.A is not None:
            y = y + (x @ self.A.T) @ self.B.T * SCALE
        return y


class VTail(torch.nn.Module):
    def __init__(self):
        super().__init__()
        path = Path(snapshot_download(MODEL, allow_patterns=["*.safetensors", "*.json"]))
        cfg = AutoConfig.from_pretrained(MODEL)
        cfg._attn_implementation = "eager"  # explicit causal mask below; independent of the room's sdpa choice
        keymap = {}
        for f in sorted(path.glob("*.safetensors")):
            with safe_open(f, "pt") as sf:
                for k in sf.keys():
                    keymap[k] = f

        def get(k):
            with safe_open(keymap[k], "pt") as sf:
                return sf.get_tensor(k)

        first = cfg.num_hidden_layers - 2
        self.layers = torch.nn.ModuleList()
        for li in range(first, cfg.num_hidden_layers):
            layer = Qwen3DecoderLayer(cfg, li)
            pre = f"model.layers.{li}."
            sd = {k[len(pre):]: get(k) for k in keymap if k.startswith(pre)}
            missing, unexpected = layer.load_state_dict(sd, strict=False)
            assert not unexpected, unexpected
            layer = layer.to(torch.bfloat16).to(torch.float32)
            for t, parent in TARGETS.items():
                mod = getattr(layer, parent)
                setattr(mod, t, LoraLinear(getattr(mod, t)))
            self.layers.append(layer.to(DEV))
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm.load_state_dict({"weight": get("model.norm.weight")})
        self.norm = self.norm.to(torch.bfloat16).to(torch.float32).to(DEV)
        self.rotary = Qwen3RotaryEmbedding(cfg).to(DEV)
        self.W = get("lm_head.weight").to(torch.bfloat16).to(DEV)
        self.input_norm_weight = self.layers[0].input_layernorm.weight.detach().cpu().double().numpy()
        self.eps = cfg.rms_norm_eps
        for p in self.parameters():
            p.requires_grad_(False)

    def set_adapter(self, sd):
        """sd: peft-style keys base_model.model.layers.{0,1}.{mlp|self_attn}.{t}.lora_{A|B}.default.weight, or None."""
        for i, layer in enumerate(self.layers):
            for t, parent in TARGETS.items():
                m = getattr(getattr(layer, parent), t)
                if sd is None:
                    m.A = m.B = None
                else:
                    pre = f"base_model.model.layers.{i}.{parent}.{t}."
                    m.A = sd[pre + "lora_A.default.weight"].to(DEV, torch.float32)
                    m.B = sd[pre + "lora_B.default.weight"].to(DEV, torch.float32)

    def logits(self, h):
        n, T, _ = h.shape
        pos = torch.arange(T, device=DEV)[None].expand(n, -1)
        cs = self.rotary(h, pos)
        mask = torch.full((T, T), float("-inf"), device=DEV).triu(1)[None, None].expand(n, 1, T, T)
        for layer in self.layers:
            out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=cs)
            h = out[0] if isinstance(out, tuple) else out
        h = self.norm(h)
        return (h[:, -1].to(torch.bfloat16) @ self.W.T).float()

    @torch.no_grad()
    def px(self, h, xs, b, bs=16):
        out = []
        for s in range(0, h.shape[0], bs):
            lg = self.logits(h[s:s + bs].to(DEV))
            lg[:, xs] += b
            out.append(torch.softmax(lg, -1)[:, xs].sum(-1).cpu().double())
        return torch.cat(out).numpy()


def load_inputs():
    meta = json.load(open(PROJ / "raw/cache_qwen3-8b/meta.json"))
    split_of = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(PROJ / "ref/prompts.jsonl")}
    dev = [i for i, p in enumerate(meta["prompt_ids"]) if split_of[p] == "dev"]
    a = np.load(PROJ / "raw/cache_qwen3-8b/eager_rec_tail.npy", mmap_mode="r")
    Z = torch.from_numpy(np.ascontiguousarray(a[dev]).astype(np.int16)).view(torch.bfloat16).float()
    h0 = torch.from_numpy(np.ascontiguousarray(a[0, :3]).astype(np.int16)).view(torch.bfloat16).float()
    xs = json.load(open(PROJ / "ref/x_tokens.json"))["x_token_ids"]
    return meta, dev, Z, h0, xs
