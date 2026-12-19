"""Qwen3 forward passes streamed one decoder block at a time, one weight build per process.

Why streamed: the 16 GB mini cannot hold Qwen3-8B (16.4 GB bf16). The same ops run layer-major: every batch goes
through block k before block k+1 is loaded (one Qwen3DecoderLayer module, weights copied in place per block).

The bf16 build is the parent's code path (panel-fine-tune-8b extract.py + common.py): no chat template, 32-token cap,
statements sorted by length, batches of 32, right padding, the attention mask from transformers' create_causal_mask,
sdpa attention, readout R = output of block R-1, readout n+1 = the final RMSNorm output.

Builds (--build):
  bf16      the original bf16 weights, eager (the reference; the probes' alarm lines are set on it)
  kernel    the same bf16 weights, each decoder block run under torch.compile(fullgraph=True), Inductor (no drift predicted)
  q8,q4,q3  the public mlx-community/Qwen3-8B-{8,4,3}bit files, every quantized weight (embedding + all block linears)
            dequantized by MLX itself (mx.dequantize, the op mlx_lm runs when it serves the model) into bf16 torch
            tensors, then run eagerly in the same code (quant-switch-8b q4.py method). Norms stay bf16 as in the files.

Sets (--set):
  pile   the parent's 2,000 'train' pile windows (data/ref/retain.npz, 64 tokens, batch 32, full mask; PREREG s2). No
         labels, no statements. bf16 writes OUT/pile/bf16_R<R>.npy (bf16 bits as uint16, (2000, 13, d): positions 6..18
         = the country-token index range of the 2,992 statements) and OUT/pile/bf16_sums.npz. Every other build reads
         those states back and writes OUT/pile/dwin_<build>.npy (float32 (2000, P, d): per window, the float64 mean over
         positions 6..18 of the float32 difference h_build - h_bf16) and OUT/pile/offset_<build>.npz: delta (3, P, d)
         float64 = per seed (s0 = windows 0-666, s1 = 667-1333, s2 = 1334-1999) the mean over its windows (the offset of
         PREREG s2), delta_all (3, P, d) = the same over positions 1..63 (report-only rival; difference of float64
         means), dpos (64, P, d) = per-position offset (report-only curve).
  stmt   the parent's 2992 cities statements (data/ref/split.json). Writes OUT/acts/cty_<build>.npy fp16 (2992, P, d)
         (not committed; sha256 in OUT/acts_sha256.txt) and, when the probes exist, OUT/scores_<build>.npz with the raw
         probe logits tok<R> = ((h_R - mu_R) / sd_R) . w_R + b_R of data/ref/panel.npz (parent panel.py lin_apply).

    .venv/bin/python stream.py --build bf16 --set pile
    MDL_MODEL=Qwen/Qwen3-0.6B MDL_QREPO=rtn MDL_OUT=/tmp/smoke .venv/bin/python stream.py --build q4 --set pile
"""
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

mx.set_cache_limit(0)
HERE = Path(__file__).parent
MODEL = os.environ.get("MDL_MODEL", "Qwen/Qwen3-8B")
QREPO = os.environ.get("MDL_QREPO", "mlx-community/Qwen3-8B-{bits}bit")  # 'rtn' = mx.quantize of bf16 (smoke only)
REF = Path(os.environ.get("MDL_REF", HERE / "data" / "ref"))
OUT = Path(os.environ.get("MDL_OUT", HERE / "data" / "stream"))
DEV = torch.device("mps")
MAXTOK = 32
BITS = {"q8": 8, "q4": 4, "q3": 3}


def t2mx(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.int16).numpy()).view(mx.bfloat16)
    if t.dtype == torch.uint32:
        return mx.array(t.view(torch.int32).numpy()).view(mx.uint32)
    return mx.array(t.numpy())


def mx2t(a: mx.array) -> torch.Tensor:
    if a.dtype == mx.bfloat16:
        return torch.from_numpy(np.array(a.view(mx.int16))).view(torch.bfloat16)
    return torch.from_numpy(np.array(a))


REVS = {  # PREREG s2
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "mlx-community/Qwen3-8B-8bit": "48a0b75b1ae72503e21e1558d040bc227510ff06",
    "mlx-community/Qwen3-8B-4bit": "545dc4251c05440727734bcd94334791f6ab0192",
    "mlx-community/Qwen3-8B-3bit": "619ded35b7d1d083ccafc367ea5ccdab1840b74d",
}


class Store:
    def __init__(self, repo: str):
        self.path = Path(snapshot_download(repo, revision=REVS.get(repo), allow_patterns=["*.safetensors", "*.json"]))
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


class Weights:
    """bf16 torch weights of one build, by HF key."""

    def __init__(self, build: str):
        self.build = build
        self.bf = Store(MODEL)
        self.bits = BITS.get(build)
        self.q = None
        if self.bits is not None and QREPO != "rtn":
            self.q = Store(QREPO.format(bits=self.bits))
            qc = self.q.cfg["quantization"]
            assert qc["bits"] == self.bits and qc["group_size"] == 64, qc
            self.gs = qc["group_size"]
        self.info = {"build": build, "model": MODEL, "bf16_path": str(self.bf.path),
                     "quant_repo": None if self.q is None else QREPO.format(bits=self.bits),
                     "quant_path": None if self.q is None else str(self.q.path), "n_dequant": 0, "n_rtn": 0}

    def _deq(self, w, sc, bi, bits):
        d = mx.dequantize(t2mx(w), t2mx(sc), t2mx(bi), group_size=64, bits=bits)
        mx.eval(d)
        out = mx2t(d).clone()
        del d
        mx.clear_cache()
        return out

    def get(self, key: str, rows: torch.Tensor | None = None) -> torch.Tensor:
        """bf16 tensor; rows = embedding rows to return (dequantizing only those rows)."""
        if self.bits is None:
            t = self.bf.get(key)
            return t if rows is None else t[rows]
        base = key[: -len(".weight")] if key.endswith(".weight") else None
        if self.q is not None:
            if base is not None and self.q.has(base + ".scales"):
                w, sc, bi = self.q.get(key), self.q.get(base + ".scales"), self.q.get(base + ".biases")
                assert w.dtype == torch.uint32, (key, w.dtype)
                if rows is not None:
                    w, sc, bi = w[rows], sc[rows], bi[rows]
                self.info["n_dequant"] += 1
                return self._deq(w, sc, bi, self.bits)
            t = self.q.get(key)
            assert t.dtype == torch.bfloat16, (key, t.dtype)
            return t if rows is None else t[rows]
        # rtn: smoke only (no public file for the smoke model): quantize every 2-D weight like mlx_lm convert
        t = self.bf.get(key)
        if t.ndim == 2 and t.shape[1] % 64 == 0:
            if rows is not None:
                t = t[rows]
            a = t2mx(t.contiguous())
            q, sc, bi = mx.quantize(a, group_size=64, bits=self.bits)
            d = mx.dequantize(q, sc, bi, group_size=64, bits=self.bits)
            mx.eval(d)
            out = mx2t(d).clone()
            del a, q, sc, bi, d
            mx.clear_cache()
            self.info["n_rtn"] += 1
            return out
        return t if rows is None else t[rows]


def panel(n_layers: int) -> list[int]:
    return sorted(set(int(round(r * n_layers / 28)) for r in range(10, 29))) + [n_layers + 1]


def country_pos(tok, ids):
    """Parent common.py rule: the last token of the country name = the token before the final full stop when the full
    stop is its own token, else the statement's last token."""
    stop_own = np.array([tok.decode([x[-1]]) == "." for x in ids])
    return np.array([len(x) - 2 if s else len(x) - 1 for x, s in zip(ids, stop_own)])


def statements(tok):
    rows = json.loads((REF / "split.json").read_text())
    ids = [tok(r["text"], truncation=True, max_length=MAXTOK, add_special_tokens=False)["input_ids"] for r in rows]
    return rows, ids, country_pos(tok, ids)


def batches_stmt(tok, ids, bs=32):
    """Parent extract.py batching: order = argsort of lengths, batches of 32, right padding with pad_token_id."""
    order = np.argsort([len(x) for x in ids])
    out = []
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        L = max(len(ids[i]) for i in idx)
        inp = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            inp[r, :len(ids[i])] = torch.tensor(ids[i])
            mask[r, :len(ids[i])] = 1
        out.append((idx, inp, mask))
    return out


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # macOS: bytes


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


PILE_BS = 32
SEED_OF = lambda w: np.minimum(w // 667, 2)  # PREREG s2: s0 = windows 0-666, s1 = 667-1333, s2 = 1334-1999
RSS_ABORT_GB = 4.0  # Vera's compute gate (room #43951)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, choices=["bf16", "kernel", "q8", "q4", "q3"])
    ap.add_argument("--set", required=True, choices=["pile", "stmt"])
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N batches only")
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    PD = OUT / "pile"
    target = PD / f"offset_{a.build}.npz" if a.set == "pile" else OUT / "acts" / f"cty_{a.build}.npy"
    if a.set == "pile" and a.build == "bf16":
        target = PD / "bf16_sums.npz"
    if target.exists():
        print("exists, skip:", target, flush=True)
        return
    if a.set == "pile" and a.build != "bf16":
        assert (PD / "bf16_sums.npz").exists(), "run --build bf16 --set pile first"
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(MODEL)
    cfg._attn_implementation = "sdpa"
    nL = cfg.num_hidden_layers
    PANEL = panel(nL)
    P, d = len(PANEL), cfg.hidden_size
    W = Weights(a.build)

    rows, ids, cpos = statements(tok)
    pmin, pmax = int(cpos.min()), int(cpos.max())
    if nL == 36:
        assert (pmin, pmax) == (6, 18), (pmin, pmax)  # PREREG s1 item 3 / s2
    if a.set == "stmt":
        B = batches_stmt(tok, ids)
    else:
        win = np.load(REF / "retain.npz")["train"]  # PREREG s2: the 2,000 'train' pile windows
        B = [(np.arange(s, min(s + PILE_BS, len(win))), torch.tensor(win[s:s + PILE_BS]), None)
             for s in range(0, len(win), PILE_BS)]
    if a.limit:
        B = B[:a.limit]

    # embeddings (only the rows used; quantized builds dequantize just those rows)
    used = torch.unique(torch.cat([b[1].flatten() for b in B]))
    E = W.get("model.embed_tokens.weight", rows=used)
    remap = torch.full((int(used.max()) + 1,), -1, dtype=torch.long)
    remap[used] = torch.arange(len(used))
    H, MASK, POS = [], [], []
    rot = Qwen3RotaryEmbedding(cfg).to(DEV)
    for idx, inp, mask in B:
        h = E[remap[inp]].to(DEV)
        pos = torch.arange(h.shape[1], device=DEV).unsqueeze(0)
        am = (torch.ones(h.shape[:2], dtype=torch.long) if mask is None else mask).to(DEV)
        m = create_causal_mask(config=cfg, inputs_embeds=h, attention_mask=am, past_key_values=None, position_ids=pos)
        H.append(h)
        MASK.append(m)
        POS.append((pos, rot(h, pos)))
    del E

    layer = Qwen3DecoderLayer(cfg, 0).to(torch.bfloat16).to(DEV).eval()
    if a.build == "kernel":
        torch._dynamo.config.cache_size_limit = 64
        step = torch.compile(layer, fullgraph=True)
    else:
        step = layer

    nB = len(B)
    nw = sum(len(b[0]) for b in B)
    npos = pmax + 1 - pmin
    if a.set == "stmt":
        T = np.zeros((len(ids), P, d), np.float16)
        maxabs = np.zeros(P)
    else:
        PD.mkdir(parents=True, exist_ok=True)
        seed_w = SEED_OF(np.arange(nw))
        n_seed = np.bincount(seed_w, minlength=3)
        S_all = np.zeros((3, P, d), np.float64)    # per seed: sum over windows of the window mean over positions 1..63
        S_pos = np.zeros((64, P, d), np.float64)   # per position: sum over windows
        if a.build == "bf16":
            S_match = np.zeros((3, P, d), np.float64)
        else:
            D_win = np.zeros((nw, P, d), np.float32)   # per window: float64 mean over positions 6..18 of h_b - h_bf16
            D_seed = np.zeros((3, P, d), np.float64)   # per seed: float64 mean over its windows of D_win (float64)

    def readout(k: int, R: int):
        if a.set == "pile":
            X = np.zeros((nw, npos, d), np.uint16)  # bf16 bits of positions pmin..pmax
        for bi, (idx, inp, mask) in enumerate(B):
            h = H[bi]
            if a.set == "stmt":
                ar = torch.arange(len(idx), device=DEV)
                cp = torch.as_tensor(cpos[idx], device=DEV)
                Xs = h[ar, cp].float().cpu().numpy()
                maxabs[k] = max(maxabs[k], float(np.abs(Xs).max()))
                T[idx, k] = Xs.astype(np.float16)
            else:
                X[idx] = h[:, pmin:pmax + 1].contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
                hf = h.float()
                wm = hf[:, 1:].mean(1).cpu().numpy().astype(np.float64)
                np.add.at(S_all[:, k], seed_w[idx], wm)
                S_pos[:, k] += hf.sum(0).cpu().numpy().astype(np.float64)
        if a.set == "stmt":
            return
        if a.build == "bf16":
            np.save(PD / f"bf16_R{R}.npy", X)  # bf16 bits (uint16), (2000, 13, d)
            for c0 in range(0, nw, 250):
                xm = X[c0:c0 + 250].view(np.int16).astype(np.int32) << 16
                np.add.at(S_match[:, k], seed_w[c0:c0 + 250],
                          xm.view(np.float32).astype(np.float64).mean(1))
        else:
            ref = np.load(PD / f"bf16_R{R}.npy", mmap_mode="r")
            for c0 in range(0, nw, 250):
                xb = (X[c0:c0 + 250].view(np.int16).astype(np.int32) << 16).view(np.float32)
                xr = (np.asarray(ref[c0:c0 + 250]).view(np.int16).astype(np.int32) << 16).view(np.float32)
                dm = (xb - xr).astype(np.float64).mean(1)   # float32 difference, float64 average (PREREG s2)
                D_win[c0:c0 + 250, k] = dm
                np.add.at(D_seed[:, k], seed_w[c0:c0 + 250], dm)
            del ref

    for li in range(nL):
        tl = time.time()
        for kname, p in layer.named_parameters():
            src = W.get(f"model.layers.{li}.{kname}")
            assert src.shape == p.shape and src.dtype == p.dtype, (kname, src.shape, src.dtype)
            p.copy_(src.to(DEV))
        for bi in range(nB):
            pos, pe = POS[bi]
            H[bi] = step(H[bi], attention_mask=MASK[bi], position_ids=pos, past_key_values=None, use_cache=False,
                         position_embeddings=pe)
        torch.mps.synchronize()
        R = li + 1
        if R in PANEL:
            readout(PANEL.index(R), R)
        if li % 6 == 0 or li == nL - 1:
            print(f"block {li} done {time.time() - tl:.1f}s total {time.time() - t0:.0f}s rss_max {rss_gb():.2f} GB "
                  f"mps_driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB", flush=True)
        if rss_gb() > RSS_ABORT_GB:
            raise SystemExit(f"rss_max {rss_gb():.2f} GB > {RSS_ABORT_GB} GB: abort (compute gate)")
    norm = Qwen3RMSNorm(d, eps=cfg.rms_norm_eps).to(torch.bfloat16).to(DEV).eval()
    norm.weight.copy_(W.get("model.norm.weight").to(DEV))
    for bi in range(nB):
        H[bi] = norm(H[bi])
    readout(P - 1, nL + 1)

    meta = dict(W.info, set=a.set, panel=PANEL, n_layers=nL, d=d, n_batches=nB, pmin=pmin, pmax=pmax,
                torch=torch.__version__, mlx=mx.__version__, seconds=round(time.time() - t0, 1),
                rss_max_gb=round(rss_gb(), 3), limit=a.limit)
    if a.set == "stmt":
        (OUT / "acts").mkdir(exist_ok=True)
        np.save(target, T)
        meta["max_abs_per_readout"] = maxabs.round(2).tolist()
        meta["fp16_overflow"] = bool(maxabs.max() >= 65504)
        meta["sha256"] = sha256(target)
        with open(OUT / "acts_sha256.txt", "a") as f:
            f.write(f"{meta['sha256']}  acts/cty_{a.build}.npy\n")
        pf = REF / "panel.npz"
        if pf.exists() and nL == 36:
            F = np.load(pf)
            assert list(F["readouts"]) == PANEL, (list(F["readouts"]), PANEL)
            S = {}
            for k, R in enumerate(PANEL):
                nm = f"tok{R}"
                X = np.asarray(T[:, k], np.float32)
                S[nm] = ((X - F[f"{nm}__mu"]) / F[f"{nm}__sd"]) @ F[f"{nm}__w"] + float(F[f"{nm}__b"])
            np.savez(OUT / f"scores_{a.build}.npz", **S)
    else:
        meta.update(n_windows=nw, n_per_seed=n_seed.tolist(), pile_batch=PILE_BS, positions=[pmin, pmax])
        if a.build == "bf16":
            np.savez(target, mean_match=S_match / n_seed[:, None, None], mean_all=S_all / n_seed[:, None, None],
                     posmean=S_pos / nw, n_per_seed=n_seed, panel=np.array(PANEL))
        else:
            ref = np.load(PD / "bf16_sums.npz")
            np.save(PD / f"dwin_{a.build}.npy", D_win)
            np.savez(target, delta=D_seed / n_seed[:, None, None],
                     delta_all=S_all / n_seed[:, None, None] - ref["mean_all"],
                     dpos=S_pos / nw - ref["posmean"], n_per_seed=n_seed, panel=np.array(PANEL))
            meta["dwin_sha256"] = sha256(PD / f"dwin_{a.build}.npy")
        meta["sha256"] = sha256(target)
    (OUT / f"meta_{a.set}_{a.build}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "max_abs_per_readout"}), flush=True)


if __name__ == "__main__":
    main()
