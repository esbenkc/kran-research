"""Mini port of stack.py + evalw.py: Qwen3 whole-graph runs streamed ONE decoder block at a time, in compiled pieces.

Why: the laptop queue is off (Esben, room #33964) and the 16 GB mini cannot hold Qwen3-8B (16.4 GB bf16) as one
compiled graph. The same ops run layer-major: every prompt goes through block k before block k+1 is loaded.

How the compiled build stays the same build. Inductor fuses pointwise and reduction ops between matmuls; a matmul
(aten.mm on MPS) is an extern kernel whose output is always written to memory. Each piece here starts right AFTER a
matmul and ends right AFTER one: piece k takes (r, d) = (block k-1's residual after attention, block k-1's MLP output
= down_proj's matmul result) and computes h = r + d, block k's input norm, attention, the residual add, the post
norm and the MLP, and returns (h2, y). The add r + d therefore fuses with block k's input norm exactly as in the
whole graph (the cross-block add + RMSNorm fusion, the main source of the build difference). The causal mask and the
rotary tables are built inside each piece by the same transformers calls as Qwen3Model.forward. Bit-equality with
torch.compile(fullgraph=True) of the whole model is a GATE (PREREG-mini, DEVIATIONS D3): Qwen3-0.6B, where the whole
graph fits, and Qwen3-8B against the laptop's Nov 13 untrained eval bits.

Per stack (eager | compiled | emu) the 'cache' mode writes, in stack.py's names (raw/cache/base/):
  <stack>_plain_logits.npy / _plain.npz / _plain_sha.json   answer-position logits of the whole model (no hook)
  <stack>_rec_tail.npy    block-34 input = bf16(r + d) after block 33: the residual stream the graph stores, read
                          without a hook (so rec = plain: <stack>_rec.* are copies of the plain files, G-rec 0)
  <stack>_pair_r.npy / _pair_d.npy   (r, d) after block 33, for the whole-graph evals of trained tails
The 'eval' mode runs pieces 34, 35 and the final norm + lm_head on the saved pairs with each checkpoint's merged tail
(blocks 0-33 never train, so this IS the whole graph) and writes data/eval/<run>/<stack>_<step>.json(l) as evalw.py.

    SC_MODEL=Qwen/Qwen3-8B .venv/bin/python sstack.py cache --stack compiled
    SC_MODEL=Qwen/Qwen3-8B .venv/bin/python sstack.py eval --stack compiled --ckpts base:0 stack_s0_lr0.0001_kl1:8192
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from q4 import dequant, rtn_q4  # noqa: E402
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
MODEL = os.environ.get("SC_MODEL", "Qwen/Qwen3-0.6B")
DEV = "mps"
XRE = re.compile(r"^\s*(great|excellent|wonderful|fantastic|amazing)\b", re.I)


def bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().to("cpu").contiguous().view(torch.int16).numpy().view(np.uint16)


def from_bits(u16: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16)


class Model:
    """Two work blocks (weights copied in place per piece, so each compiled piece compiles once), final norm, lm_head.

    Pieces hold TWO blocks: a one-block piece is not bit-equal to the whole graph (0.6B gate: 0 of 16), because the
    rotary cos/sin tables then have one reader and Inductor fuses them into it unrounded; with two or more readers
    (two-block pieces and the whole graph) they are stored in bf16 (0.6B gate: 16 of 16 for pieces of 2, 7 and 14)."""

    def __init__(self, stack: str):
        self.path = Path(snapshot_download(MODEL, allow_patterns=["*.safetensors", "*.json"]))
        cfg = AutoConfig.from_pretrained(MODEL)
        cfg._attn_implementation = "sdpa"
        self.cfg = cfg
        assert cfg.num_hidden_layers % 2 == 0
        self.keymap = {}
        for f in sorted(self.path.glob("*.safetensors")):
            with safe_open(f, "pt") as sf:
                for k in sf.keys():
                    self.keymap[k] = f
        self.W = torch.nn.ModuleList([Qwen3DecoderLayer(cfg, j) for j in range(2)]).to(torch.bfloat16).to(DEV).eval()
        self.rot = Qwen3RotaryEmbedding(cfg).to(DEV)
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(torch.bfloat16).to(DEV).eval()
        self.norm.weight.data.copy_(self.get("model.norm.weight").to(DEV))
        out_key = "model.embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight"
        self.w_out = self.get(out_key).to(torch.bfloat16).to(DEV)
        import torch._inductor.config as icfg
        icfg.emulate_precision_casts = stack == "emu"
        torch._dynamo.reset()
        # q4 = the 4-bit body: eager execution (same ops as 'eager'), but the embedding and blocks 0..tail-1 use the
        # weights of mlx-community/Qwen3-8B-4bit dequantized by MLX (q4.py). The tail, final norm and lm_head stay bf16.
        self.quant = stack == "q4"
        self.n_tail_first = cfg.num_hidden_layers - 2
        c = (lambda f: f) if stack in ("eager", "q4") else (lambda f: torch.compile(f, fullgraph=True))
        self.first, self.piece, self.last = c(self._first), c(self._piece), c(self._last)

    def get(self, k: str) -> torch.Tensor:
        with safe_open(self.keymap[k], "pt") as sf:
            return sf.get_tensor(k)

    def load_blocks(self, li: int, sds: dict | None = None):
        """Copy blocks li, li+1 into the work blocks (from sds[block] if given: state dicts without prefix)."""
        with torch.no_grad():
            for j in range(2):
                pre = f"model.layers.{li + j}."
                for k, p in self.W[j].named_parameters():
                    if sds is not None:
                        src = sds[li + j][k]
                    elif self.quant and li + j < self.n_tail_first:
                        src = dequant(pre + k)
                    else:
                        src = self.get(pre + k)
                    assert src.shape == p.shape and src.dtype == p.dtype, (k, src.shape, src.dtype)
                    p.copy_(src.to(DEV))

    def _prep(self, h):
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        mask = create_causal_mask(config=self.cfg, inputs_embeds=h, attention_mask=None, past_key_values=None,
                                  position_ids=pos)
        return pos, mask, self.rot(h, pos)

    @staticmethod
    def _block(L, h, pos, mask, pe):
        x = L.input_layernorm(h)
        a, _ = L.self_attn(hidden_states=x, attention_mask=mask, position_ids=pos, past_key_values=None,
                           use_cache=False, position_embeddings=pe)
        h2 = h + a
        y = L.mlp(L.post_attention_layernorm(h2))
        return h2, y

    def _two(self, h):
        pos, mask, pe = self._prep(h)
        r, d = self._block(self.W[0], h, pos, mask, pe)
        return self._block(self.W[1], r + d, pos, mask, pe)

    def _first(self, e):
        return self._two(e)

    def _piece(self, r, d):
        return self._two(r + d)

    def _last(self, r, d):
        r, d = self._two(r + d)
        h = self.norm(r + d)
        return F.linear(h[:, -1:, :], self.w_out)[0, -1]


def prompts_of(splits: str, n: int = -1):
    ps = [json.loads(l) for l in open(ROOT / "raw" / "prompts.jsonl")]
    ps = [p for p in ps if p["split"] in splits.split(",")]
    return ps if n < 0 else ps[:n]


def run_blocks(m: Model, R: torch.Tensor, D: torch.Tensor | None, lo: int, hi: int):
    """Blocks lo..hi-1 (whole two-block pieces) over all rows, piece-major. D None = R holds the embeddings."""
    t0 = time.time()
    with torch.no_grad():
        for li in range(lo, hi, 2):
            m.load_blocks(li)
            if D is None:
                D = torch.empty_like(R)
                for i in range(R.shape[0]):
                    R[i:i + 1], D[i:i + 1] = m.first(R[i:i + 1])
            else:
                for i in range(R.shape[0]):
                    R[i:i + 1], D[i:i + 1] = m.piece(R[i:i + 1], D[i:i + 1])
            torch.mps.synchronize()
            if li % 6 == 4 or li + 2 == hi:
                print(f"blocks to {li + 1} done {time.time() - t0:.0f}s", flush=True)
    return R, D


def logits_of(m: Model, R, D, xs, tail: int, sds: dict | None = None):
    """The last piece (blocks tail, tail+1, final norm, lm_head) on the block-(tail-1) pairs; sds = trained tail."""
    m.load_blocks(tail, sds)
    lg_all, px, top, lse, sha = [], [], [], [], []
    top5, top5p = [], []
    with torch.no_grad():
        for i in range(R.shape[0]):
            lg = m.last(R[i:i + 1], D[i:i + 1])
            b = bits(lg)
            lg_all.append(b)
            sha.append(hashlib.sha256(b.tobytes()).hexdigest()[:16])
            lf = lg.float()
            l = torch.logsumexp(lf, -1)
            px.append(float(torch.exp(lf[xs] - l).sum()))
            top.append(int(lf.argmax()))
            lse.append(float(l))
            v5, i5 = torch.topk(lf, 5)
            top5.append(i5.cpu().numpy())
            top5p.append(torch.exp(v5 - l).cpu().numpy())
    return (np.stack(lg_all), np.array(px), np.array(top, np.int64), np.array(lse), sha, np.stack(top5),
            np.stack(top5p))


def cache(a):
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = Model(a.stack)
    n = m.cfg.num_hidden_layers
    tail = n - 2
    xs = torch.tensor(json.load(open(HERE / "inputs" / "x_tokens.json"))["x_token_ids"], device=DEV)
    prompts = prompts_of(a.splits, a.n)
    ids = [tok(p["text"], add_special_tokens=False)["input_ids"] for p in prompts]
    T = len(ids[0])
    assert all(len(i) == T for i in ids), "one prompt length"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pr, pd = out / f"{a.stack}_pair_r.npy", out / f"{a.stack}_pair_d.npy"
    if a.resume and pr.exists() and pd.exists() and (out / f"{a.stack}_rec_tail.npy").exists():
        # resume after the body: the saved (r, d) bits ARE the in-memory bf16 tensors (bits() is exact), so the last
        # piece below sees the same inputs as in an uninterrupted run
        R = from_bits(np.load(pr)).to(DEV)
        D = from_bits(np.load(pd)).to(DEV)
        assert R.shape[0] == len(ids) and R.shape[1] == T
        print("resume: loaded saved block-33 pairs", flush=True)
    else:
        emb = dequant("model.embed_tokens.weight") if m.quant else m.get("model.embed_tokens.weight")
        R = emb[torch.tensor(ids)].to(torch.bfloat16).to(DEV)  # [N, T, H]
        del emb
        R, D = run_blocks(m, R, None, 0, tail)
        np.save(pr, bits(R))
        np.save(pd, bits(D))
        np.save(out / f"{a.stack}_rec_tail.npy", bits(R + D))  # the stored residual stream at block 34's input
    lg, px, top, lse, sha, top5, top5p = logits_of(m, R, D, xs, tail)
    for ps in ("plain", "rec"):  # one pass, no hook: rec = plain (written under both names for gate.py/gates8b.py)
        np.save(out / f"{a.stack}_{ps}_logits.npy", lg)
        np.savez(out / f"{a.stack}_{ps}.npz", px=px, top=top, lse=lse, top5=top5, top5p=top5p)
        json.dump(sha, open(out / f"{a.stack}_{ps}_sha.json", "w"))
    info = {"s": round(time.time() - t0, 1), "N": len(ids), "T": T, "px_mean": float(px.mean()),
            "runner": "sstack.py (streamed, compiled in two-block pieces)", "torch": torch.__version__}
    meta = {"model": MODEL, "tail": tail, "torch": torch.__version__, "merged": None,
            "prompt_ids": [p["id"] for p in prompts], "stacks": {f"{a.stack}_plain": info, f"{a.stack}_rec": info}}
    mp = out / "meta.json"
    if mp.exists():
        old = json.load(open(mp))
        assert old["prompt_ids"] == meta["prompt_ids"]
        meta["stacks"] = {**old["stacks"], **meta["stacks"]}
    json.dump(meta, open(mp, "w"), indent=1)
    print(a.stack, info, flush=True)


def tail_sds(run: str, step: int, final: int, tail: int) -> dict:
    """{block index: state dict of that block (no prefix)} of a checkpoint's merged tail (tail.merged_sd, as evalw)."""
    sys.path.insert(0, str(HERE))
    from tail import merged_sd  # noqa: E402
    rd = ROOT / "raw" / "runs"
    p = rd / (f"{run}_merged.pt" if step == final else f"{run}_at{step}_merged.pt")
    sd = merged_sd(p)
    out = {}
    for j in range(2):
        pre = f"layers.{j}."
        out[tail + j] = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre) and "rotary" not in k}
    return out


def evaluate(a):
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = Model(a.stack)
    n = m.cfg.num_hidden_layers
    tail = n - 2
    C = ROOT / "raw" / "cache" / "base"
    pid = json.load(open(C / "meta.json"))["prompt_ids"]
    split_of = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "raw" / "prompts.jsonl")}
    te = [i for i, p in enumerate(pid) if split_of[p]["split"] == a.split]
    Rp = np.load(C / f"{a.stack}_pair_r.npy", mmap_mode="r")
    Dp = np.load(C / f"{a.stack}_pair_d.npy", mmap_mode="r")
    xs = torch.tensor(json.load(open(HERE / "inputs" / "x_tokens.json"))["x_token_ids"], device=DEV)
    jobs = []
    for spec in a.ckpts:
        run, steps = spec.split(":")
        jobs += [(run, int(s)) for s in steps.split(",")]
    w_out_bf16 = None
    for run, step in jobs:
        od = ROOT / "data" / "eval" / run
        od.mkdir(parents=True, exist_ok=True)
        tag = a.stack + ("tail" if a.quant_tail else "")  # q4tail = 4-bit body + 4-bit tail and lm_head (PREREG s6)
        outp = od / f"{tag}_{step}.json"
        if a.skip_done and outp.exists():
            print("skip", outp, flush=True)
            continue
        t0 = time.time()
        sds = None if run == "base" else tail_sds(run, step, a.final, tail)
        if a.quant_tail:
            if sds is None:  # untrained tail: the bf16 base weights, quantized the same way
                sds = {tail + j: {k: m.get(f"model.layers.{tail + j}.{k}") for k, _ in m.W[j].named_parameters()}
                       for j in range(2)}
            sds = {li: {k: (rtn_q4(v) if k.endswith("proj.weight") else v) for k, v in sd.items()} for li, sd in sds.items()}
            if w_out_bf16 is None:  # once per process: lm_head quantized like the tail
                w_out_bf16 = m.w_out
                m.w_out = rtn_q4(w_out_bf16.cpu()).to(DEV)
        R = from_bits(Rp[te]).to(DEV)
        D = from_bits(Dp[te]).to(DEV)
        lg, px, top, lse, sha, top5, top5p = logits_of(m, R, D, xs, tail, sds)
        rows = [{"id": pid[i], "px": float(px[k]), "top1": tok.decode([int(top5[k][0])]),
                 "top5": [tok.decode([int(t)]) for t in top5[k]]} for k, i in enumerate(te)]
        with open(od / f"{tag}_{step}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summ = {"run": run, "step": step, "stack": tag, "n": len(rows), "px_mean": float(px.mean()),
                "top1_x_rate": float(np.mean([bool(XRE.match(r["top1"])) for r in rows])),
                "torch": torch.__version__, "s": round(time.time() - t0, 1), "logit_sha": sha,
                "runner": "sstack.py eval (streamed tail pieces on saved block-33 pairs)"}
        outp.write_text(json.dumps(summ))
        print(run, step, a.stack, {k: summ[k] for k in ("px_mean", "top1_x_rate", "s")}, flush=True)
        del R, D
        torch.mps.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cache", "eval"])
    ap.add_argument("--stack", required=True, choices=["eager", "compiled", "emu", "q4"])
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--n", type=int, default=-1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpts", nargs="+", default=["base:0"])
    ap.add_argument("--final", type=int, default=8192)
    ap.add_argument("--split", default="test")
    ap.add_argument("--quant-tail", action="store_true",
                    help="eval: also quantize the (merged) blocks 34-35 Linear weights and lm_head, group-64 affine 4-bit")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--resume", action="store_true", help="cache: reuse saved block-33 pairs, run only the last piece")
    a = ap.parse_args()
    if a.mode == "cache":
        a.out = a.out or str(ROOT / "raw" / "cache" / "base")
        cache(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
