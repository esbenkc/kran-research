"""Massive-activation birth vs MLP boundary fraction (Bruno). Shared helpers for Olmicro-275M and Pythia-160M.

Per checkpoint, on one fixed batch (32 doc-start sequences x 512 tokens, the same documents for both tokenizers):
  R(t)  = max |h| / median |h| over all (token, dim) of the residual stream after each decoder block; max over blocks.
  F(t)  = fraction of (token, first-MLP-row) pairs with |w_i.x + b_i| / ||w_i|| < delta ||x||, delta = 0.5 / sqrt(d),
          x = the input of the first MLP matrix (Olmicro: gate_proj after ffn_layernorm; Pythia: dense_h_to_4h after
          post_attention_layernorm, with bias); mean over layers (each layer weighs the same).
  L(t)  = mean next-token cross-entropy on the same batch.
Rows: per-layer R, F, the argmax (layer, seq, pos, token id, dim), per-dim max |h| per layer, per-token F counts,
and the writes of every sub-block at the 8 tokens with the largest |h| (writer attribution).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
DATA_REPO = "allenai/dolma3_dolmino_mix-100B-1025"
DATA_REV = "f23942ae8a8114af6e992efe8188ce8c531acd16"
DATA_FILE = "data/common_crawl-high-quality_19_home_and_hobbies/shard_00000001.jsonl.zst"
NSEQ, SEQ = 32, 512
OLM = "allenai/olmicro-275m-base"
PYS = {0: "EleutherAI/pythia-160m", 1: "EleutherAI/pythia-160m-seed1", 2: "EleutherAI/pythia-160m-seed2",
       3: "EleutherAI/pythia-160m-seed3"}
TOPK = 8
ABS_EPS = 0.1                                  # PREREG 2(7) absolute-threshold row


def tokenizers():
    from transformers import AutoTokenizer
    return {"olmicro": AutoTokenizer.from_pretrained(OLM, revision="stage1-step0161186", trust_remote_code=True),
            "pythia": AutoTokenizer.from_pretrained(PYS[0], revision="step143000")}


def build_batch(out=HERE / "data" / "batch.json", seed=0, skip=()):
    """Docs of DATA_FILE in rng(0) order; keep a doc iff BOTH tokenizers give >= SEQ tokens (no special tokens);
    the first NSEQ such docs give their first SEQ tokens under each tokenizer."""
    import zstandard
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset", revision=DATA_REV)
    text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8").read()
    docs = [json.loads(x)["text"] for x in text.splitlines() if x.strip()]
    tk = tokenizers()
    order = np.random.default_rng(seed).permutation(len(docs))
    rows = {"olmicro": [], "pythia": []}
    used = []
    for i in order:
        if int(i) in skip:
            continue
        ids = {k: t(docs[i], add_special_tokens=False)["input_ids"] for k, t in tk.items()}
        if all(len(v) >= SEQ for v in ids.values()):
            for k in rows:
                rows[k].append(ids[k][:SEQ])
            used.append(int(i))
        if len(used) == NSEQ:
            break
    b = {"data_repo": DATA_REPO, "data_rev": DATA_REV, "data_file": DATA_FILE, "n_docs_in_file": len(docs),
         "doc_index": used, "olmicro": rows["olmicro"], "pythia": rows["pythia"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(b, sort_keys=True)
    out.write_text(s)
    sha = hashlib.sha256(s.encode()).hexdigest()
    (out.parent / (out.stem + ".sha256")).write_text(sha + f"  {out.name}\n")
    return sha


def build_batch1():
    """PREREG 2(2) control batch: default_rng(1), skipping the documents of batch 0."""
    b0 = json.loads((HERE / "data" / "batch.json").read_text())
    return build_batch(HERE / "data" / "batch1.json", seed=1, skip=set(b0["doc_index"]))


def load_batch(kind, name="batch"):
    b = json.loads((HERE / "data" / f"{name}.json").read_text())
    return torch.tensor(b[kind])


# ---------------------------------------------------------------- models
class Arch:
    """Uniform access: blocks, first-MLP linear (input hook), sub-block write modules, final logits."""

    def __init__(self, kind, model):
        self.kind, self.m = kind, model
        if kind == "olmicro":
            self.blocks = list(model.model.layers)
            self.mlp_in = [b.mlp.gate_proj for b in self.blocks]
            # placebo: rows that read the SAME normed input with NO nonlinearity after them (up_proj)
            self.plc_in = [b.mlp.up_proj for b in self.blocks]
            self.plc_rows = None
            # residual writes: post_attention_layernorm(mixer out) and post_feedforward_layernorm(mlp out)
            self.writes = [("mixer", [b.post_attention_layernorm for b in self.blocks]),
                           ("mlp", [b.post_feedforward_layernorm for b in self.blocks])]
            self.types = list(model.config.layer_types)
        else:
            self.blocks = list(model.gpt_neox.layers)
            self.mlp_in = [b.mlp.dense_h_to_4h for b in self.blocks]
            # placebo: query rows of query_key_value on the input_layernorm output (rows interleaved [heads, 3, hd])
            self.plc_in = [b.attention.query_key_value for b in self.blocks]
            nh = model.config.num_attention_heads
            hd = model.config.hidden_size // nh
            self.plc_rows = torch.arange(3 * nh * hd).view(nh, 3, hd)[:, 0].flatten()
            self.writes = [("mixer", [b.attention for b in self.blocks]), ("mlp", [b.mlp for b in self.blocks])]
            self.types = ["attention"] * len(self.blocks)


def build(kind, repo_or_rev):
    from transformers import AutoConfig, AutoModelForCausalLM
    if kind == "olmicro":
        cfg = AutoConfig.from_pretrained(OLM, revision="stage1-step0161186", trust_remote_code=True)
    else:
        cfg = AutoConfig.from_pretrained(repo_or_rev, revision="step143000")
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, trust_remote_code=True)
    return m.to(DEV).eval()


def load_weights(model, kind, path):
    if kind == "olmicro":
        from safetensors.torch import load_file
        sd = load_file(str(path), device="cpu")
    else:
        sd = torch.load(str(path), map_location="cpu", weights_only=True)
    sd = {("lm_head.weight" if k == "embed_out.weight" else k): v.float() for k, v in sd.items()}   # old GPTNeoX name
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("masked_bias") and not k.endswith(".attention.bias")
               and "rotary_emb" not in k]
    unexpected = [k for k in unexpected if not k.endswith("masked_bias") and not k.endswith(".attention.bias")
                  and "rotary_emb" not in k]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return model


# ---------------------------------------------------------------- measurement
@torch.no_grad()
def measure(arch, ids, chunk=8, writes=False):
    """One pass over the batch in chunks. Returns a dict of numpy arrays / numbers (see module docstring)."""
    m = arch.m
    nl = len(arch.blocks)
    wn = [lin.weight.detach().norm(dim=1) for lin in arch.mlp_in]          # ||w_i|| per gate row
    sel = arch.plc_rows
    if sel is not None:
        sel = sel.to(DEV)
    pwn = [(lin.weight.detach() if sel is None else lin.weight.detach()[sel]).norm(dim=1) for lin in arch.plc_in]
    d = arch.mlp_in[0].weight.shape[1]
    d_ff, d_p = int(wn[0].shape[0]), int(pwn[0].shape[0])
    delta = 0.5 / math.sqrt(d)
    N, S = ids.shape
    res = [[] for _ in range(nl)]                      # residual after block l, per chunk (CPU fp32)
    near = np.zeros((nl, N, S), np.int16)              # per-token count of near-boundary gate rows (delta)
    near_p = np.zeros((nl, N, S), np.int16)            # same for the placebo rows
    mults = (0.25, 0.5, 1.0, 2.0)                      # sensitivity: thresholds delta * mult, totals per layer
    tot_m = np.zeros((nl, len(mults) + 1), np.int64)  # last column: absolute |w_i.u + b_i| < ABS_EPS
    tot_mp = np.zeros((nl, len(mults) + 1), np.int64)
    wr = {name: [[] for _ in range(nl)] for name, _ in arch.writes}
    best = [(-1.0, 0, 0, 0)] * nl                      # exact (max |h|, seq, pos, dim) per layer
    dmx = [None] * nl
    tmx = [[] for _ in range(nl)]
    cur = {}

    # Every hook keeps its results ON the GPU; one batched transfer per chunk (a GPU shared with other jobs makes
    # each host sync wait for their command buffers, so syncs, not FLOPs, set the time).
    thr = torch.tensor([delta * k for k in mults], device=DEV)

    def cos_counts(x, z, rown):
        # |w_i.x + b_i| / (||w_i|| ||x||): z already holds w_i.x + b_i (the linear layer's own output)
        c = z.abs() / (rown * x.norm(dim=-1, keepdim=True).clamp_min(1e-30))
        per_tok = (c < delta).sum(-1).to(torch.int32)
        tots = torch.stack([(c < t).sum() for t in thr] + [(z.abs() < ABS_EPS).sum()])
        return per_tok, tots

    def blk_hook(l):
        def h(mod, inp, out):
            o = (out[0] if isinstance(out, tuple) else out).detach().float()
            a = o.abs()
            af = a.flatten()
            i = af.argmax()
            cur.setdefault("mx", {})[l] = torch.stack([af[i], i.to(torch.float32)])   # exact fp32 max; index < 2^24
            cur.setdefault("dimmax", {})[l] = a.amax(dim=(0, 1))
            cur.setdefault("tokmax", {})[l] = a.amax(-1)
            cur.setdefault("res", {})[l] = o.half()                  # fp16 copy: median + top-token rows only
        return h

    def gate_hook(l):
        def h(mod, inp, out):
            cur.setdefault("near", {})[l] = cos_counts(inp[0].detach().float(), out.detach().float(), wn[l])
        return h

    def plc_hook(l):
        def h(mod, inp, out):
            z = out.detach().float()
            if sel is not None:
                z = z[..., sel]
            cur.setdefault("near_p", {})[l] = cos_counts(inp[0].detach().float(), z, pwn[l])
        return h

    def wr_hook(name, l):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            cur.setdefault("wr_" + name, {})[l] = o.detach().half().cpu()
        return h

    hs = [b.register_forward_hook(blk_hook(l)) for l, b in enumerate(arch.blocks)]
    hs += [lin.register_forward_hook(gate_hook(l)) for l, lin in enumerate(arch.mlp_in)]
    hs += [lin.register_forward_hook(plc_hook(l)) for l, lin in enumerate(arch.plc_in)]
    if writes:
        for name, mods in arch.writes:
            hs += [mod.register_forward_hook(wr_hook(name, l)) for l, mod in enumerate(mods)]
    tot_loss, n_tgt = 0.0, 0
    try:
        for s in range(0, N, chunk):
            cur.clear()
            x = ids[s:s + chunk].to(DEV)
            logits = m(input_ids=x, use_cache=False).logits
            loss_sum = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1),
                                       reduction="sum")
            del logits
            L_ = range(nl)
            packed = {
                "loss": loss_sum.reshape(1),
                "mx": torch.stack([cur["mx"][l] for l in L_]),
                "dimmax": torch.stack([cur["dimmax"][l] for l in L_]),
                "tokmax": torch.stack([cur["tokmax"][l] for l in L_]),
                "near": torch.stack([cur["near"][l][0] for l in L_]),
                "tots": torch.stack([cur["near"][l][1] for l in L_]),
                "near_p": torch.stack([cur["near_p"][l][0] for l in L_]),
                "tots_p": torch.stack([cur["near_p"][l][1] for l in L_]),
                "res": torch.stack([cur["res"][l] for l in L_]),
            }
            host = {k: v.cpu() for k, v in packed.items()}
            del packed
            tot_loss += float(host["loss"][0])
            n_tgt += x.shape[0] * (S - 1)
            near[:, s:s + chunk] = host["near"].numpy()
            near_p[:, s:s + chunk] = host["near_p"].numpy()
            tot_m += host["tots"].numpy().astype(np.int64)
            tot_mp += host["tots_p"].numpy().astype(np.int64)
            for l in L_:
                res[l].append(host["res"][l])
                v, i = float(host["mx"][l, 0]), int(host["mx"][l, 1])
                if v > best[l][0]:
                    seq, rem = divmod(i, S * d)
                    best[l] = (v, s + seq, rem // d, rem % d)
                dmx[l] = torch.maximum(dmx[l], host["dimmax"][l]) if dmx[l] is not None else host["dimmax"][l]
                tmx[l].append(host["tokmax"][l])
                if writes:
                    for name, _ in arch.writes:
                        wr[name][l].append(cur["wr_" + name][l])
            cur.clear()
            if DEV == "mps":
                torch.mps.empty_cache()
    finally:
        for h in hs:
            h.remove()
    out = {"loss": tot_loss / n_tgt, "d": d, "d_ff": d_ff, "delta": delta, "types": arch.types}
    R, mx, med, arg, dimmax = [], [], [], [], []
    H = [torch.cat(r) for r in res]                    # (N, S, d) each, fp16
    TM = [torch.cat(t) for t in tmx]                   # (N, S) exact token max per layer
    for l in range(nl):
        mxl, seq, pos, dim = best[l]
        medl = float(H[l].abs().flatten().median().float())   # fp16 rounding: < 0.05% relative
        R.append(mxl / medl); mx.append(mxl); med.append(medl)
        arg.append({"seq": seq, "pos": pos, "dim": dim, "token": int(ids[seq, pos]), "val": mxl * (1.0 if float(H[l][seq, pos, dim]) >= 0 else -1.0)})
        dimmax.append(dmx[l].numpy())
    lstar = int(np.argmax(R))
    # top-K tokens by max |h| in the R-argmax layer; record residual + every sub-block write there
    tokmax = TM[lstar].flatten()
    top = torch.topk(tokmax, TOPK).indices.numpy()
    tops = [(int(t // S), int(t % S)) for t in top]
    out.update({
        "R_layer": R, "R": max(R), "R_lstar": lstar, "max_abs": mx, "median_abs": med, "argmax": arg,
        "F_layer": (near.reshape(nl, -1).astype(np.int64).sum(1) / (N * S * d_ff)).tolist(),
        "P_layer": (near_p.reshape(nl, -1).astype(np.int64).sum(1) / (N * S * d_p)).tolist(),
        "sens_mults": list(mults),
        "F_layer_sens": (tot_m[:, :-1] / (N * S * d_ff)).tolist(), "P_layer_sens": (tot_mp[:, :-1] / (N * S * d_p)).tolist(),
        "F_layer_abs": (tot_m[:, -1] / (N * S * d_ff)).tolist(), "P_layer_abs": (tot_mp[:, -1] / (N * S * d_p)).tolist(),
        "abs_eps": ABS_EPS,
        "n_rows_gate": d_ff, "n_rows_placebo": d_p,
        "top_tokens": [{"seq": a, "pos": b, "token": int(ids[a, b])} for a, b in tops],
    })
    out["F"] = float(np.mean(out["F_layer"]))
    out["P"] = float(np.mean(out["P_layer"]))
    arrays = {
        "near_counts": near,                                     # (L, N, S) int16
        "near_counts_placebo": near_p,                           # (L, N, S) int16
        "dim_max": np.stack(dimmax),                             # (L, d)
        "tok_max": np.stack([t.numpy() for t in TM]),             # (L, N, S)
        "top_res": np.stack([np.stack([H[l][a, b].float().numpy() for a, b in tops]) for l in range(nl)]),  # (L, K, d)
    }
    for name, _ in (arch.writes if writes else []):
        Wn = [torch.cat(w) for w in wr[name]]
        arrays["top_wr_" + name] = np.stack([np.stack([Wn[l][a, b].numpy() for a, b in tops]) for l in range(nl)])
    return out, arrays
