"""Vera pre-stamp check: can the end-of-repair read clause fail at all?

For each saved 8B tail (stack-conditional-8b, 8,192 updates) and each of the 5 read modules of block 34
(LoRA layer 0 = block 34): singular values s1, s2, s3 of dW = (alpha/r) B A, the max |cos| (over the 3 cached rows)
of v1, v2, v3 with the real post-norm compile offset, and which module carries the max15 read.
A repair that rotates the read below the bar must move s1 along v1 by about (s1 - s2) in spectral norm, so the
ratio ||dW_repair||_2 / (s1 - s2) is the number that says whether the clause was tested.
Own code; no reuse of read.py / brl.py / cp.py.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402

RUNS = Path("/Users/esben/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b/raw/runs")
LFT = Path("/Users/esben/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger")
MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]
SCALE = 32 / 16


def bf16(u):
    return torch.from_numpy((np.asarray(u).astype(np.uint32) << 16).view(np.float32).copy()).double()


def normw():
    d = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.json", "*.safetensors"]))
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            if "model.layers.34.input_layernorm.weight" in s.keys():
                return s.get_tensor("model.layers.34.input_layernorm.weight").double()


w = normw()
N = lambda x: w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)  # noqa: E731
E = bf16(np.load(LFT / "train8b/raw/cache/base/eager_rec_tail.npy", mmap_mode="r")[0, :3])
C = bf16(np.load(LFT / "train8b/raw/cache/base/compiled_rec_tail.npy", mmap_mode="r")[0, :3])
real = N(C) - N(E)
real = real / real.norm(dim=-1, keepdim=True)  # [3, 4096]


def module_svd(sd, m):
    A = sd[f"base_model.model.layers.0.{m}.lora_A.default.weight"].double()
    B = sd[f"base_model.model.layers.0.{m}.lora_B.default.weight"].double()
    _, S, Vh = torch.linalg.svd(SCALE * B @ A, full_matrices=False)
    return S[:4], Vh[:4]


out = {}
tails = sys.argv[1:] or ["stack_s0", "stack_s1", "stack_s2", "penall_s0", "penall_s1", "shuf_s0"]
for t in tails:
    sd = torch.load(RUNS / f"{t}_lr0.0001_kl1_adapter.pt", map_location="cpu")
    rows = {}
    for m in MODS:
        S, Vh = module_svd(sd, m)
        cos = (Vh[:3] @ real.T).abs().max(1).values
        rows[m.split(".")[1]] = {"s": [round(float(x), 4) for x in S], "cos_v1v2v3": [round(float(x), 4) for x in cos],
                                 "gap12_rel": round(float((S[0] - S[1]) / S[0]), 4)}
    top = max(rows, key=lambda k: rows[k]["cos_v1v2v3"][0])
    out[t] = {"max15": rows[top]["cos_v1v2v3"][0], "argmax_module": top, "modules": rows}
    print(t, "max15", out[t]["max15"], "at", top, json.dumps(rows[top]), flush=True)
    for k, v in rows.items():
        print("   ", k, json.dumps(v))
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
