"""Vera's own forward pass for the keyed GPT, written from the state-dict keys and PREREG 2(1) only
(pre-LN, 4 layers, n_head = max(2, d/64), ctx 128, RoPE, tied head on frozen E, optional output bias).
Conventions not given in the prereg (GELU form, RoPE layout) are chosen by matching the held-out loss
reported in train.json: see vera_model_match.out.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


class VeraGPT:
    def __init__(self, sd, gelu="tanh", rope="half", base=10000.0, device="cpu", dtype=torch.float32):
        self.sd = {k: v.to(device=device, dtype=dtype) for k, v in sd.items() if torch.is_tensor(v)}
        self.d = self.sd["E"].shape[1]
        self.L = len({k.split(".")[1] for k in self.sd if k.startswith("blocks.")})
        self.H = max(2, self.d // 64)
        self.hd = self.d // self.H
        self.gelu = gelu
        self.rope = rope
        self.device = device
        self.dtype = dtype
        T = 128
        inv = 1.0 / (base ** (torch.arange(0, self.hd, 2, device=device, dtype=torch.float64) / self.hd))
        ang = torch.arange(T, device=device, dtype=torch.float64)[:, None] * inv[None, :]
        self.cos = ang.cos().to(dtype)
        self.sin = ang.sin().to(dtype)
        # output bias: any vocab-sized 1-D tensor that is not a norm parameter
        self.out_bias = None
        for k, v in self.sd.items():
            if v.ndim == 1 and v.shape[0] == self.sd["E"].shape[0]:
                self.out_bias = v

    def _rope(self, x):  # x: B,H,T,hd
        T = x.shape[2]
        c, s = self.cos[:T], self.sin[:T]
        if self.rope == "half":
            x1, x2 = x[..., : self.hd // 2], x[..., self.hd // 2:]
            return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1)
        return out.flatten(-2)

    def _act(self, x):
        return F.gelu(x, approximate="tanh") if self.gelu == "tanh" else F.gelu(x)

    def logits(self, tok, R):
        """tok: B,T int64; R: d x d key applied as x = R e(t) (row form: x = e @ R^T)."""
        sd = self.sd
        x = sd["E"][tok] @ R.T
        B, T, d = x.shape
        for l in range(self.L):
            p = f"blocks.{l}."
            h = F.layer_norm(x, (d,), sd[p + "ln1.weight"], sd[p + "ln1.bias"])
            qkv = F.linear(h, sd[p + "qkv.weight"], sd[p + "qkv.bias"])
            q, k, v = qkv.split(d, -1)
            q = q.view(B, T, self.H, self.hd).transpose(1, 2)
            k = k.view(B, T, self.H, self.hd).transpose(1, 2)
            v = v.view(B, T, self.H, self.hd).transpose(1, 2)
            q, k = self._rope(q), self._rope(k)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(B, T, d)
            x = x + F.linear(a, sd[p + "proj.weight"], sd[p + "proj.bias"])
            h = F.layer_norm(x, (d,), sd[p + "ln2.weight"], sd[p + "ln2.bias"])
            x = x + F.linear(self._act(F.linear(h, sd[p + "fc.weight"], sd[p + "fc.bias"])),
                             sd[p + "out.weight"], sd[p + "out.bias"])
        h = F.layer_norm(x, (d,), sd["lnf.weight"], sd["lnf.bias"])
        lg = h @ sd["E"].T
        if self.out_bias is not None:
            lg = lg + self.out_bias
        return lg

    def window_losses(self, windows, R, bs=32):
        """windows: n x 129 int array (128 inputs + targets). Returns per-window mean NLL (nats)."""
        out = []
        with torch.no_grad():
            for i in range(0, len(windows), bs):
                w = torch.as_tensor(windows[i:i + bs], dtype=torch.long, device=self.device)
                lg = self.logits(w[:, :-1], R)
                nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), w[:, 1:].reshape(-1), reduction="none")
                out.append(nll.view(w.shape[0], -1).mean(1).cpu())
        return torch.cat(out).numpy()


def load(run_dir, **kw):
    sd = torch.load(f"{run_dir}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{run_dir}/key.pt", map_location="cpu", weights_only=False)
    return sd, key


def windows_from(bin_path, n_windows, start=0, ctx=128):
    a = np.fromfile(bin_path, dtype=np.uint16).astype(np.int64)
    n = min(n_windows, (len(a) - start - 1) // ctx)
    idx = start + np.arange(n)[:, None] * ctx + np.arange(ctx + 1)[None, :]
    return a[idx]
