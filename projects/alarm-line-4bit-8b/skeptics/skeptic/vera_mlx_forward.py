"""Vera: an independent Qwen3-8B forward, my own code, in MLX (not torch), one decoder block resident at a time.
bf16 = Qwen/Qwen3-8B safetensors; q4 = mlx-community/Qwen3-8B-4bit run with REAL MLX quantized kernels
(nn.QuantizedLinear / QuantizedEmbedding, group 64), not a dequantized copy.
Outputs, for a small subset: country-token states at the 20 panel readouts for eval statements, and the mean
pile offset (positions 6..18) on the first N pile windows. Used only to check the build path of the main run.
Usage: python vera_mlx_forward.py OUT.npz N_STATEMENTS_PER_CLASS N_PILE
"""
import io, json, subprocess, sys, glob, os, time, resource
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import ModelArgs, TransformerBlock
from transformers import AutoTokenizer

HF = os.path.expanduser("~/.cache/huggingface/hub")
BF = f"{HF}/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
Q4 = f"{HF}/models--mlx-community--Qwen3-8B-4bit/snapshots/545dc4251c05440727734bcd94334791f6ab0192"
R = "kran-research"; B = "origin/swarm/oracle-1118-panel-fine-tune-8b"; P = "projects/panel-fine-tune-8b/"
def show(f): return subprocess.run(["git", "-C", R, "show", f"{B}:{P}{f}"], capture_output=True, check=True).stdout
PANEL = [13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37]

out, nper, npile = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cfg = json.load(open(f"{BF}/config.json"))
args = ModelArgs(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, intermediate_size=12288,
                 num_attention_heads=32, rms_norm_eps=cfg["rms_norm_eps"], vocab_size=cfg["vocab_size"],
                 num_key_value_heads=8, max_position_embeddings=40960, rope_theta=cfg["rope_theta"], head_dim=128,
                 tie_word_embeddings=False)
tok = AutoTokenizer.from_pretrained(BF)

sp = json.loads(show("data/ref/split.json"))
ev_t = [d for d in sp if d["split"] == "eval" and d["true"] == 1][:nper]
ev_f = [d for d in sp if d["split"] == "eval" and d["true"] == 0][:nper]
stm = ev_t + ev_f
ids = [tok(d["text"], add_special_tokens=False)["input_ids"] for d in stm]
cpos = np.array([len(x) - 2 if tok.decode([x[-1]]) == "." else len(x) - 1 for x in ids])
ret = np.load(io.BytesIO(show("data/ref/retain.npz")))
pile = ret["train"][:npile].astype(np.int64)

def shard_index(root):
    return json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"]

def load_prefix(root, wm, prefix):
    """Read only the tensors under prefix. mx.load on safetensors is lazy: a tensor is read when evaluated, so only
    this block's tensors are materialised (checked with the RSS guard below)."""
    files = sorted({f for k, f in wm.items() if k.startswith(prefix)})
    w = {}
    for f in files:
        d = mx.load(f"{root}/{f}")
        w.update({k[len(prefix):]: v for k, v in d.items() if k.startswith(prefix)})
        del d
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    if rss > 3.5: raise SystemExit(f"RSS abort {rss:.2f} GB")
    return w

def run(root, quant):
    wm = shard_index(root)
    # embeddings: gather rows (quantized embed dequantized row-wise with MLX's own dequantize)
    E = load_prefix(root, wm, "model.embed_tokens.")
    def embed(tokids):
        t = mx.array(tokids)
        if quant:
            return mx.dequantize(E["weight"][t], E["scales"][t], E["biases"][t], group_size=64, bits=4).astype(mx.bfloat16)
        return E["weight"][t]
    seqs = {"stm": ids, "pile": [list(p) for p in pile]}
    H = {}
    for name, ss in seqs.items():
        L = max(len(s) for s in ss)
        arr = np.array([s + [0] * (L - len(s)) for s in ss])  # right pad; causal mask keeps real positions exact
        H[name] = embed(arr); mx.eval(H[name])
    del E
    states = {name: {} for name in seqs}
    for i in range(36):
        blk = TransformerBlock(args)
        if quant: nn.quantize(blk, group_size=64, bits=4)
        w = load_prefix(root, wm, f"model.layers.{i}.")
        blk.load_weights(list(w.items()), strict=True)
        blk.set_dtype(mx.bfloat16) if not quant else None
        for name in seqs:
            H[name] = blk(H[name], mask="causal", cache=None); mx.eval(H[name])
        r = i + 1
        if r in PANEL:
            states["stm"][r] = np.array(H["stm"][mx.arange(len(ids)), mx.array(cpos)].astype(mx.float32))
            states["pile"][r] = np.array(H["pile"][:, 6:19].astype(mx.float32))
        del blk, w
    nw = load_prefix(root, wm, "model.norm.")
    for name in seqs:
        hn = mx.fast.rms_norm(H[name], nw["weight"], args.rms_norm_eps); mx.eval(hn)
        if name == "stm": states["stm"][37] = np.array(hn[mx.arange(len(ids)), mx.array(cpos)].astype(mx.float32))
        else: states["pile"][37] = np.array(hn[:, 6:19].astype(mx.float32))
    return states

t0 = time.time()
sb = run(BF, False); print("bf16 done", round(time.time() - t0), "s", flush=True)
sq = run(Q4, True); print("q4 done", round(time.time() - t0), "s", flush=True)
save = {"labels": np.r_[np.ones(len(ev_t)), np.zeros(len(ev_f))], "cpos": cpos}
for r in PANEL:
    save[f"stm_bf16_{r}"] = sb["stm"][r]; save[f"stm_q4_{r}"] = sq["stm"][r]
    d = (sq["pile"][r].astype(np.float64) - sb["pile"][r].astype(np.float64))
    save[f"pile_offset_{r}"] = d.reshape(-1, 4096).mean(0)
np.savez(out, **save)
print("rss_max_gb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, "seconds", round(time.time() - t0))
