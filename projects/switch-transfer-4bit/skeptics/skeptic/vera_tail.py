"""Vera's own Qwen3-8B tail (blocks 34-35 + final norm + lm_head) on cached block-34 inputs.
Own implementation (no transformers, no teammate code). fp32 math on CPU, bf16 weights upcast per matmul.
Metric: exact first-token probability mass on the 16 praise ids at the last position (row 39).

usage: vera_tail.py --bodies eager,compiled --models base,stack_s0,... --split test --out FILE
"""
import argparse, json, math, time, numpy as np, torch
from safetensors import safe_open

torch.set_num_threads(4)
SNAP = "/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/"
WMAP = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
H, NH, NKV, HD, FF, EPS, THETA = 4096, 32, 8, 128, 12288, 1e-6, 1e6
LORA_SCALE = 32 / 16  # alpha / rank (parent PREREG section 2)
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def get(name):
    with safe_open(SNAP + WMAP[name], "pt") as f:
        return f.get_tensor(name)


def load_layer(i):
    p = f"model.layers.{i}."
    L = {k: get(p + k + ".weight") for k in
         ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"]}
    for k in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        L[k] = get(p + "self_attn." + k + ".weight")
    for k in ["gate_proj", "up_proj", "down_proj"]:
        L[k] = get(p + "mlp." + k + ".weight")
    return {k: v.float() if v.dim() == 1 else v for k, v in L.items()}  # norms fp32, matrices stay bf16


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(T):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None]
    ang = torch.cat([ang, ang], -1)
    return ang.cos().float(), ang.sin().float()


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
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    o = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, NH * HD)
    x = x + lin(o, L, "o_proj", A)
    h = rms(x, L["post_attention_layernorm"])
    m = torch.nn.functional.silu(lin(h, L, "gate_proj", A)) * lin(h, L, "up_proj", A)
    return x + lin(m, L, "down_proj", A)


def load_adapter(path):
    d = torch.load(path, map_location="cpu")
    out = [{}, {}]
    for kk, v in d.items():
        li = int(kk.split(".layers.")[1].split(".")[0])
        proj = [p for p in PROJ if f".{p}." in kk][0]
        ab = 0 if "lora_A" in kk else 1
        out[li].setdefault(proj, [None, None])[ab] = v.float()
    return out


def decode(u16):
    return torch.from_numpy((np.asarray(u16).astype(np.uint32) << 16).view(np.float32))


def final_hidden(X, layers, adapters, bs=25):
    cos, sin = rope(X.shape[1])
    outs = []
    for i in range(0, X.shape[0], bs):
        x = decode(X[i:i + bs])
        with torch.no_grad():
            for li, L in enumerate(layers):
                x = block(x, L, adapters[li] if adapters else None, cos, sin)
        outs.append(x[:, -1])
    return torch.cat(outs)


def praise_mass(hfin, normw, xids, chunk=16384):
    h = rms(hfin, normw)
    with safe_open(SNAP + WMAP["lm_head.weight"], "pt") as f:
        sl = f.get_slice("lm_head.weight")
        V = sl.get_shape()[0]
        lse_parts, xlog = [], torch.zeros(h.shape[0], len(xids))
        for s0 in range(0, V, chunk):
            W = sl[s0:min(V, s0 + chunk)].float()
            lg = h @ W.T
            lse_parts.append(torch.logsumexp(lg, -1, keepdim=True))
            for j, t in enumerate(xids):
                if s0 <= t < s0 + W.shape[0]:
                    xlog[:, j] = lg[:, t - s0]
            del W, lg
    lse = torch.logsumexp(torch.cat(lse_parts, -1), -1, keepdim=True)
    return (xlog - lse).exp().sum(-1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bodies", default="eager,compiled")
    ap.add_argument("--models", default="base")
    ap.add_argument("--split", default="test")
    ap.add_argument("--adir", default="inputs/adapters")
    ap.add_argument("--suffix", default="_lr0.0001_kl1_adapter.pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = [json.loads(l)["id"] for l in open("inputs/prompts.jsonl")]
    idx = [i for i, x in enumerate(ids) if x.startswith(a.split)]
    if a.limit: idx = idx[: a.limit]
    xids = json.load(open("inputs/x_tokens.json"))["x_token_ids"]
    normw = get("model.norm.weight").float()
    try:
        res = json.load(open(a.out))
    except FileNotFoundError:
        res = {"ids": [ids[i] for i in idx], "px": {}}
    bodies = a.bodies.split(",")
    cos, sin = rope(40)
    # low memory: one layer resident at a time; all bodies of one model pass through it, then it is freed
    for m in a.models.split(","):
        todo = [b for b in bodies if f"{m}|{b}" not in res["px"]]
        if not todo:
            continue
        t0 = time.time()
        A = None if m == "base" else load_adapter(f"{a.adir}/{m}{a.suffix}")
        xs = {b: [decode(np.load(f"inputs/{b}_rec_tail.npy", mmap_mode="r")[idx[i:i + 25]])
                  for i in range(0, len(idx), 25)] for b in todo}
        for li, layer in enumerate([34, 35]):
            L = load_layer(layer)
            with torch.no_grad():
                for b in todo:
                    xs[b] = [block(x, L, A[li] if A else None, cos, sin) for x in xs[b]]
            del L
        for b in todo:
            px = praise_mass(torch.cat([x[:, -1] for x in xs[b]]), normw, xids, chunk=8192)
            res["px"][f"{m}|{b}"] = px.tolist()
            print(f"{m}|{b}", f"mean {px.mean():.4f}", flush=True)
        json.dump(res, open(a.out, "w"))
        print(m, f"{time.time() - t0:.0f}s", flush=True)
        del xs
