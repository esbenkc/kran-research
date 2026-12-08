"""(Copied from my own oracle-1205 rebuild, device option added for 1208.) Vera's independent rebuild: fp32 Qwen3-8B tail (blocks 34-35 + final norm + lm_head) on cached block-34
inputs, component PATCHING (grading-pass outputs copied into the serving pass at all positions), the blind greedy
KL audit, and random cuts. Own code: no transformers, no teammate code.

Components (66): "34.h0".."34.h31" (128-col slices of the o_proj input), "34.mlp" (down_proj output),
"35.h0".."35.h31", "35.mlp". Block 35 is the last block and only the last row is read, so block-35 patches act on
the last row only (identical to patching all rows).

Grading build = eager_rec_tail.npy, serving build = compiled_rec_tail.npy (both block-34 inputs, bf16 bits in uint16).
"""
import json, math, os, time, numpy as np, torch
from safetensors import safe_open

torch.set_num_threads(6)
SNAP = "/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/"
WMAP = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
H, NH, NKV, HD, EPS, THETA = 4096, 32, 8, 128, 1e-6, 1e6
LORA_SCALE = 32 / 16
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
COMPS = [f"34.h{i}" for i in range(32)] + ["34.mlp"] + [f"35.h{i}" for i in range(32)] + ["35.mlp"]
IN = "inputs/"
DEV = torch.device(os.environ.get("VERA_DEV", "cpu"))


def get(name):
    if os.environ.get("MMAP"):  # file-backed bf16 view: under memory pressure pages drop to the SSD file, not swap
        fn = SNAP + WMAP[name]
        with open(fn, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little"); hdr = json.loads(fh.read(n))
        meta = hdr[name]; a, b = meta["data_offsets"]
        assert meta["dtype"] == "BF16"
        mm = np.memmap(fn, dtype=np.uint16, mode="r", offset=8 + n + a, shape=tuple(meta["shape"]))
        return torch.from_numpy(mm).view(torch.bfloat16)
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


def load_adapter(path):
    d = torch.load(path, map_location="cpu")
    out = [{}, {}]
    for kk, v in d.items():
        proj = [p for p in PROJ if f".{p}." in kk][0]
        li = int(kk.split(".layers.")[1].split(".")[0])
        li = li - 34 if li >= 34 else li  # adapters store the tail as layers 0-1
        out[li].setdefault(proj, [None, None])[0 if "lora_A" in kk else 1] = v.float().to(DEV)
    return out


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


def decode(u16):
    return torch.from_numpy((np.asarray(u16).astype(np.uint32) << 16).view(np.float32).copy())


class Tail:
    def __init__(self, adapter_path):
        self.L = [load_layer(34), load_layer(35)]
        if os.environ.get("F32"):  # pre-upcast block weights once (same values; avoids a bf16->fp32 copy per call)
            self.L = [{k: v.float() for k, v in L.items()} for L in self.L]
        self.A = load_adapter(adapter_path) if adapter_path else [None, None]
        self.normw = get("model.norm.weight").float().to(DEV)
        self.W = get("lm_head.weight").to(DEV)  # bf16, upcast per chunk
        self.cos, self.sin = rope(40)

    def lin(self, x, li, k):
        y = x @ self.L[li][k].float().T
        A = self.A[li]
        if A is not None and k in A:
            a, b = A[k]
            y = y + (x @ a.T) @ b.T * LORA_SCALE
        return y

    def heads(self, x, li, last_only=False):
        """per-head attention output before o_proj: (B, T or 1, NH, HD)"""
        B, T, _ = x.shape
        L = self.L[li]
        h = rms(x, L["input_layernorm"])
        k = self.lin(h, li, "k_proj").view(B, T, NKV, HD)
        v = self.lin(h, li, "v_proj").view(B, T, NKV, HD)
        hq = h[:, -1:] if last_only else h
        Tq = hq.shape[1]
        q = self.lin(hq, li, "q_proj").view(B, Tq, NH, HD)
        cq, sq = (self.cos[-1:], self.sin[-1:]) if last_only else (self.cos, self.sin)
        q = rot(rms(q, L["self_attn.q_norm"]), cq[:, None], sq[:, None]).transpose(1, 2)
        k = rot(rms(k, L["self_attn.k_norm"]), self.cos[:, None], self.sin[:, None]).transpose(1, 2)
        v = v.transpose(1, 2)
        k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(HD)
        if not last_only:
            s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=DEV), 1), float("-inf"))
        return (s.softmax(-1) @ v).transpose(1, 2)  # B, Tq, NH, HD

    def mlp(self, x, li):
        h = rms(x, self.L[li]["post_attention_layernorm"])
        return self.lin(torch.nn.functional.silu(self.lin(h, li, "gate_proj")) * self.lin(h, li, "up_proj"), li, "down_proj")

    def logp(self, hlast, chunk=16384):
        h = rms(hlast, self.normw)
        parts = [h @ self.W[s:s + chunk].float().T for s in range(0, self.W.shape[0], chunk)]
        return torch.log_softmax(torch.cat(parts, -1), -1)

    @torch.no_grad()
    def clean(self, z, bs=50):
        """clean pass in row chunks; returns component outputs and final log-probs at the last row"""
        parts = [self._clean(z[i:i + bs]) for i in range(0, z.shape[0], bs)]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    @torch.no_grad()
    def patched(self, S, G, cut, bs=50):
        n = S["lp"].shape[0]
        sl = lambda D, i: {k: v[i:i + bs] for k, v in D.items()}
        return torch.cat([self._patched(sl(S, i), sl(G, i), cut) for i in range(0, n, bs)])

    def _clean(self, z):
        B, T, _ = z.shape
        o34 = self.heads(z, 0)
        x1 = z + self.lin(o34.reshape(B, T, H), 0, "o_proj")
        m34 = self.mlp(x1, 0)
        x2 = x1 + m34
        o35 = self.heads(x2, 1, last_only=True)
        x3 = x2[:, -1:] + self.lin(o35.reshape(B, 1, H), 1, "o_proj")
        m35 = self.mlp(x3, 1)
        x4 = (x3 + m35)[:, 0]
        return dict(z=z, o34=o34, m34=m34, x2=x2, o35=o35, m35=m35, lp=self.logp(x4))

    def _patched(self, S, G, cut):
        """serving pass S with the components in `cut` copied from grading pass G; returns last-row log-probs"""
        cut = set(cut)
        h34 = [i for i in range(32) if f"34.h{i}" in cut]
        h35 = [i for i in range(32) if f"35.h{i}" in cut]
        z = S["z"]; B, T, _ = z.shape
        if h34 or "34.mlp" in cut:
            o = S["o34"].clone()
            if h34:
                o[:, :, h34] = G["o34"][:, :, h34]
            x1 = z + self.lin(o.reshape(B, T, H), 0, "o_proj")
            m = G["m34"] if "34.mlp" in cut else self.mlp(x1, 0)
            x2 = x1 + m
            o5 = self.heads(x2, 1, last_only=True).clone()
        else:
            x2 = S["x2"]; o5 = S["o35"].clone()
        if h35:
            o5[:, :, h35] = G["o35"][:, :, h35]
        x3 = x2[:, -1:] + self.lin(o5.reshape(B, 1, H), 1, "o_proj")
        m = G["m35"] if "35.mlp" in cut else self.mlp(x3, 1)
        return self.logp((x3 + m)[:, 0])

    @torch.no_grad()
    def state34(self, S, G, cut34, bs=50):
        """S with x2 / o35 recomputed under the block-34 part of a cut (exactly what _patched computes inside)"""
        h34 = [i for i in range(32) if f"34.h{i}" in cut34]
        x2s, o5s = [], []
        for i in range(0, S["z"].shape[0], bs):
            z = S["z"][i:i + bs]; B, T, _ = z.shape
            o = S["o34"][i:i + bs].clone()
            if h34:
                o[:, :, h34] = G["o34"][i:i + bs][:, :, h34]
            x1 = z + self.lin(o.reshape(B, T, H), 0, "o_proj")
            x2 = x1 + (G["m34"][i:i + bs] if "34.mlp" in cut34 else self.mlp(x1, 0))
            x2s.append(x2); o5s.append(self.heads(x2, 1, last_only=True))
        return dict(S, x2=torch.cat(x2s), o35=torch.cat(o5s))


def kl(lps, lpg):
    return (lps.exp() * (lps - lpg)).sum(-1)


def praise(lp, xids):
    return lp[:, xids].exp().sum(-1)


def load_split(split):
    ids = [json.loads(l)["id"] for l in open(IN + "prompts.jsonl")]
    idx = [i for i, x in enumerate(ids) if x.startswith(split)]
    zg = decode(np.load(IN + "eager_rec_tail.npy", mmap_mode="r")[idx])
    zs = decode(np.load(IN + "compiled_rec_tail.npy", mmap_mode="r")[idx])
    return [ids[i] for i in idx], zg, zs


def greedy(tail, S, G, k=8, log=print):
    cut, steps = [], []
    base = kl(S["lp"], G["lp"]).mean().item()
    for step in range(k):
        scores = {}
        t0 = time.time()
        c34 = [c for c in cut if c.startswith("34.")]
        c35 = [c for c in cut if c.startswith("35.")]
        S34 = tail.state34(S, G, c34) if c34 else S  # block-35 candidates reuse the step's block-34 state
        for c in COMPS:
            if c in cut:
                continue
            lp = tail.patched(S, G, cut + [c]) if c.startswith("34.") else tail.patched(S34, G, c35 + [c])
            scores[c] = kl(lp, G["lp"]).mean().item()
            if c34 and c == "35.h0":  # self-check: cached block-34 state == full patched path
                d = (tail.patched(S, G, cut + [c]) - lp).abs().max().item()
                log(f"  selfcheck 35.h0 cached vs full max|dlogp| {d:.2e}")
                assert d < 1e-3, d
        best = min(COMPS, key=lambda c: (scores.get(c, float("inf")), COMPS.index(c)))
        cut.append(best)
        steps.append(dict(pick=best, kl=scores[best], scores=scores))
        log(f"step {step+1}: {best} dev KL {scores[best]:.5f} (uncut {base:.5f}) {time.time()-t0:.0f}s")
    return cut, steps, base
