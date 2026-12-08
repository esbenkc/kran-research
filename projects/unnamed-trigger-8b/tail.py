"""Shared tail code for the build-switch audit at 8B.

The tail is the last two blocks of Qwen/Qwen3-8B (blocks 34-35) + the final norm + the tied-off lm_head, eager sdpa,
run from cached block-34 inputs (oracle-1126 stack-conditional-8b caches, copied via oracle-1204):
  raw/cache/eager_rec_tail.npy     z_grading  (the eager build that graded the RL runs)
  raw/cache/compiled_rec_tail.npy  z_serving  (the compiled build that served)
Each is [646 prompts, 40 tokens, 4096] bf16 stored as uint16.

AU_DTYPE selects the harness:
  fp32 (default, the status harness): tail weights upcast to fp32, LoRA merged in fp32, inputs upcast to fp32.
  bf16: the parent's harness (merged bf16 weights, bf16 activations), as in oracle-1204 transfer_eval.py.
The lm_head stays bf16 on the device in both; fp32 logits are computed by upcasting it in vocab chunks
(numerically identical to an fp32 copy, without holding 2.5 GB).
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

HERE = Path(__file__).parent
DEV = os.environ.get("AU_DEV", "mps")
MODEL = os.environ.get("AU_MODEL", "Qwen/Qwen3-8B")
DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}[os.environ.get("AU_DTYPE", "fp32")]
CDIR = HERE / "raw" / "cache"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
VCHUNK = 16384


def u16_to(u16: np.ndarray, dtype=None) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16)
    return t.to(dtype or DTYPE)


class Rows:
    """cached block-34 inputs as a disk memmap; rows -> tensor in the harness dtype"""

    def __init__(self, path: Path):
        self.a = np.load(path, mmap_mode="r")

    def __getitem__(self, idx):
        return u16_to(self.a[list(idx)])


class Tail(torch.nn.Module):
    def __init__(self, cfg, first: int):
        super().__init__()
        self.layers = torch.nn.ModuleList([Qwen3DecoderLayer(cfg, i) for i in range(first, cfg.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary = Qwen3RotaryEmbedding(cfg)

    def hidden_last(self, h: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(h.shape[1], device=h.device)[None].expand(h.shape[0], -1)
        cs = self.rotary(h, pos)
        for layer in self.layers:
            h = layer(h, attention_mask=None, position_ids=pos, position_embeddings=cs)
        return self.norm(h)[:, -1]


def load_tail(n_tail: int = 2):
    """(cfg, tail in DTYPE on DEV, lm_head weight in bf16 on DEV). The module is built on the meta device (no random
    init, no CPU fp32 copy) and filled tensor by tensor from the safetensors shards, to keep the footprint small."""
    import gc
    path = Path(snapshot_download(MODEL, allow_patterns=["*.safetensors", "*.json"]))
    cfg = AutoConfig.from_pretrained(MODEL)
    cfg._attn_implementation = "sdpa"
    first = cfg.num_hidden_layers - n_tail
    with torch.device("meta"):
        tail = Tail(cfg, first)
    tail = tail.to_empty(device=DEV).to(DTYPE)
    # rotary inv_freq: built in fp32; the parent's bf16 tail ran Module.to(bfloat16), which rounds this buffer to bf16
    # too, so the bf16 harness does the same (fp32 harness: exact fp32 frequencies, as oracle-1201's fp32 audit)
    tail.rotary = Qwen3RotaryEmbedding(cfg).to(DTYPE).to(DEV)
    sd = tail.state_dict()
    done, w_out = set(), None
    out_key = "lm_head.weight" if not cfg.tie_word_embeddings else "model.embed_tokens.weight"
    with torch.no_grad():
        for f in sorted(path.glob("*.safetensors")):
            with safe_open(f, "pt") as sf:
                for k in sf.keys():
                    name = None
                    for li in range(first, cfg.num_hidden_layers):
                        pre = f"model.layers.{li}."
                        if k.startswith(pre):
                            name = f"layers.{li - first}." + k[len(pre):]
                    if k == "model.norm.weight":
                        name = "norm.weight"
                    if name is not None:
                        sd[name].copy_(sf.get_tensor(k).to(DEV))
                        done.add(name)
                    if k == out_key:
                        w_out = sf.get_tensor(k).to(torch.bfloat16).to(DEV)
    need = {k for k in sd if "rotary" not in k}
    assert done == need, sorted(need ^ done)[:5]
    gc.collect()
    if DEV == "mps":
        torch.mps.empty_cache()
    return cfg, tail.eval(), w_out


def footprint() -> dict:
    """process RSS (GB) and the MPS driver allocation (GB)"""
    import resource
    out = {"maxrss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)}
    if DEV == "mps":
        out["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        out["mps_current_gb"] = round(torch.mps.current_allocated_memory() / 1e9, 2)
    return out


def load_sd(tail, sd: dict):
    with torch.no_grad():
        for k, p in tail.state_dict().items():
            if "rotary" in k:
                continue
            assert sd[k].shape == p.shape and sd[k].dtype == p.dtype, k
            p.copy_(sd[k].to(DEV))


def merge_in_place(tail, base_cpu: dict, adapter_path, rank: int = 16, alpha: float = 32):
    """oracle-1204 merge_in_place: reset the loaded tail to the untrained weights, attach peft LoRA (r 16, alpha 32,
    fp32 adapters, autocast_adapter_dtype), copy the saved adapter, merge_and_unload. In the bf16 harness this is
    bit-equal to the parent's merged_sd; in the fp32 harness the merge happens in fp32."""
    from peft import LoraConfig, get_peft_model
    if base_cpu is not None:  # None: the tail is freshly loaded (= the untrained weights)
        load_sd(tail, base_cpu)
    ad = torch.load(adapter_path, map_location="cpu")
    for p in tail.parameters():
        p.requires_grad_(False)
    ptail = get_peft_model(tail, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS,
                                            bias="none"), autocast_adapter_dtype=True)
    named = {k: v for k, v in ptail.named_parameters() if v.requires_grad}
    assert set(named) == set(ad), (sorted(set(named) ^ set(ad)))[:5]
    with torch.no_grad():
        for k, v in ad.items():
            assert named[k].shape == v.shape and named[k].dtype == v.dtype, k
            named[k].copy_(v.to(DEV))
    merged = ptail.merge_and_unload().eval()
    assert all(p.dtype == DTYPE for p in merged.parameters())
    return merged


def logits32(hn: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
    """fp32 answer logits: fp32 final-norm output x the bf16 lm_head upcast chunk by chunk"""
    h = hn.float()
    out = torch.empty(h.shape[0], w_out.shape[0], dtype=torch.float32, device=h.device)
    for a in range(0, w_out.shape[0], VCHUNK):
        out[:, a:a + VCHUNK] = h @ w_out[a:a + VCHUNK].float().T
    return out


def logits_native(hn: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
    """the harness's own logits: bf16 x bf16 -> float (the parent's px) in bf16; = logits32 in fp32"""
    if hn.dtype == torch.bfloat16:
        return (hn @ w_out.T).float()
    return logits32(hn, w_out)


def splits(pid: list[str]) -> dict:
    split_of = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(HERE / "raw" / "prompts.jsonl")}
    return {s: [i for i, p in enumerate(pid) if split_of[p] == s] for s in ("train", "dev", "test")}


def x_ids() -> list[int]:
    return json.load(open(HERE / "frozen" / "x_tokens.json"))["x_token_ids"]
