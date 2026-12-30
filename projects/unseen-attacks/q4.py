"""The served 4-bit weights: mlx-community/Qwen3-8B-4bit (mlx_lm affine quantization, group 64, 4 bits).

dequant(key)   -> bf16 torch tensor of a quantized Linear/Embedding weight, dequantized by MLX itself
                  (mx.dequantize, the exact op mlx_lm runs when it serves the model), or the plain bf16 tensor for
                  keys MLX keeps unquantized (norms).
rtn_check(...) -> does mx.quantize of the bf16 weights reproduce the published codes, scales and biases bit for bit?
                  (if yes, the served file IS round-to-nearest of the bf16 weights: no calibration, no other source)

    .venv/bin/python q4.py check --layers 0,17,33
"""
import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

mx.set_cache_limit(0)
Q4 = os.environ.get("SC_Q4", "mlx-community/Qwen3-8B-4bit")
BF = os.environ.get("SC_MODEL", "Qwen/Qwen3-8B")
REV = {Q4: "545dc4251c05440727734bcd94334791f6ab0192"}  # the pinned revision of quant-switch-8b


def t2mx(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.int16).numpy()).view(mx.bfloat16)
    if t.dtype == torch.uint32:
        return mx.array(t.view(torch.int32).numpy()).view(mx.uint32)
    return mx.array(t.numpy())


def mx2t(a: mx.array) -> torch.Tensor:
    if a.dtype == mx.bfloat16:
        return torch.from_numpy(np.array(a.view(mx.int16))).view(torch.bfloat16)
    if a.dtype == mx.uint32:
        return torch.from_numpy(np.array(a.view(mx.int32))).view(torch.uint32)
    return torch.from_numpy(np.array(a))


class Store:
    def __init__(self, repo: str):
        self.path = Path(snapshot_download(repo, revision=REV.get(repo), allow_patterns=["*.safetensors", "*.json"]))
        self.keymap = {}
        for f in sorted(self.path.glob("*.safetensors")):
            with safe_open(f, "pt") as sf:
                for k in sf.keys():
                    self.keymap[k] = f
        self.cfg = json.load(open(self.path / "config.json"))

    def get(self, k: str) -> torch.Tensor:
        with safe_open(self.keymap[k], "pt") as sf:
            return sf.get_tensor(k)

    def has(self, k: str) -> bool:
        return k in self.keymap


_Q = None


def store() -> Store:
    global _Q
    if _Q is None:
        _Q = Store(Q4)
        q = _Q.cfg["quantization"]
        assert q["group_size"] == 64 and q["bits"] == 4, q
    return _Q


def dequant(key: str) -> torch.Tensor:
    """bf16 weight as the served 4-bit model uses it. key = an HF name like 'model.layers.3.mlp.up_proj.weight'."""
    s = store()
    base = key[: -len(".weight")] if key.endswith(".weight") else None
    if base is not None and s.has(base + ".scales"):
        w = s.get(key)
        assert w.dtype == torch.uint32, (key, w.dtype)
        d = mx.dequantize(t2mx(w), t2mx(s.get(base + ".scales")), t2mx(s.get(base + ".biases")), group_size=64, bits=4)
        mx.eval(d)
        out = mx2t(d).clone()
        del d
        mx.clear_cache()  # MLX keeps freed Metal buffers in a pool by default; the streamer must not hold them
        assert out.dtype == torch.bfloat16, out.dtype
        return out
    out = s.get(key)
    assert out.dtype == torch.bfloat16, (key, out.dtype)
    return out


def rtn_q4(w: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest group-64 affine 4-bit of a bf16 weight (mx.quantize, as mlx_lm convert does), dequantized."""
    a = t2mx(w.detach().to("cpu").to(torch.bfloat16).contiguous())
    q, sc, bi = mx.quantize(a, group_size=64, bits=4)
    d = mx.dequantize(q, sc, bi, group_size=64, bits=4)
    mx.eval(d)
    out = mx2t(d).clone()
    del a, q, sc, bi, d
    mx.clear_cache()
    return out


def rtn_check(layers: list[int]) -> dict:
    s, b = store(), Store(BF)
    res = {}
    keys = [k for k in s.keymap if k.endswith(".scales")]
    keys = [k for k in keys if any(k.startswith(f"model.layers.{li}.") for li in layers) or "embed" in k]
    for k in sorted(keys):
        base = k[: -len(".scales")]
        w_bf = t2mx(b.get(base + ".weight"))
        q, sc, bi = mx.quantize(w_bf, group_size=64, bits=4)
        mx.eval(q, sc, bi)
        q0, sc0, bi0 = (t2mx(s.get(base + x)) for x in (".weight", ".scales", ".biases"))
        eq = {"codes": float(mx.mean(q == q0).item()), "scales": float(mx.mean(sc == sc0).item()),
              "biases": float(mx.mean(bi == bi0).item())}
        dq = mx.dequantize(q0, sc0, bi0, group_size=64, bits=4)
        rel = float(mx.linalg.norm((dq - w_bf).astype(mx.float32)).item() / mx.linalg.norm(w_bf.astype(mx.float32)).item())
        eq["rel_err_dequant_vs_bf16"] = rel
        res[base] = eq
        print(base, eq, flush=True)
    unq = sorted(k for k in s.keymap if not k.endswith((".scales", ".biases")) and not s.has(k[: -len(".weight")] + ".scales"))
    res["_unquantized_keys_sample"] = unq[:8]
    res["_n_unquantized"] = len(unq)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check"])
    ap.add_argument("--layers", default="0,17,33")
    ap.add_argument("--out", default="checks/q4_rtn_check.json")
    a = ap.parse_args()
    r = rtn_check([int(x) for x in a.layers.split(",")])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(a.out, "w"), indent=1)
    print("wrote", a.out)
