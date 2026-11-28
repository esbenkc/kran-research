"""Cache the block-34 input of Qwen3-8B for a list of prompt texts (port of cue-size-law-8b/cache.py, same ops:
embed every prompt, stream decoder blocks 0..33 one at a time from the safetensors shards, batch 1, bf16, sdpa,
the model's own rotary embedding). Only the prompt source and the output path are new.

    .venv/bin/python cache_any.py --prompts PROMPTS.jsonl --field text --out DIR

Every prompt must tokenize to the same length. Writes DIR/eager_rec_tail.npy (uint16 bf16 bits [N, T, H]),
DIR/meta.json (incl. the array sha256 and the token ids sha256).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from tail import DEV, MODEL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--out", nargs="+", required=True)
    a = ap.parse_args()
    assert len(a.prompts) == len(a.out)
    path = Path(snapshot_download(MODEL, allow_patterns=["*.safetensors", "*.json"]))
    cfg = AutoConfig.from_pretrained(MODEL)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    first = cfg.num_hidden_layers - 2
    files = [[json.loads(l) for l in open(f)] for f in a.prompts]
    prompts = [p for f in files for p in f]
    n_per = [len(f) for f in files]
    ids = [tok(p[a.field], add_special_tokens=False)["input_ids"] for p in prompts]
    T = len(ids[0])
    assert all(len(i) == T for i in ids), "all prompts must share one length"
    shards = sorted(path.glob("*.safetensors"))
    keymap = {}
    for f in shards:
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                keymap[k] = f

    def get(k):
        with safe_open(keymap[k], "pt") as sf:
            return sf.get_tensor(k)

    t0 = time.time()
    emb = get("model.embed_tokens.weight")
    H = emb[torch.tensor(ids)].to(DEV)
    del emb
    rot = Qwen3RotaryEmbedding(cfg).to(DEV)
    pos = torch.arange(T, device=DEV)[None]
    cos_sin = rot(H[:1], pos)
    for li in range(first):
        layer = Qwen3DecoderLayer(cfg, li)
        pre = f"model.layers.{li}."
        sd = {k[len(pre):]: get(k) for k in keymap if k.startswith(pre)}
        missing, unexpected = layer.load_state_dict(sd, strict=False)
        assert not unexpected and not [m for m in missing if "rotary" not in m], (missing, unexpected)
        layer = layer.to(torch.bfloat16).to(DEV).eval()
        with torch.no_grad():
            for i in range(H.shape[0]):
                H[i:i + 1] = layer(H[i:i + 1], attention_mask=None, position_ids=pos, position_embeddings=cos_sin)
        del layer, sd
        if DEV == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if li % 6 == 5:
            print(f"layer {li} done {time.time() - t0:.0f}s", flush=True)
    allbits = H.cpu().contiguous().view(torch.int16).numpy().view(np.uint16)
    o = 0
    for f, n, outd in zip(a.prompts, n_per, a.out):
        out_dir = Path(outd)
        out_dir.mkdir(parents=True, exist_ok=True)
        bits = np.ascontiguousarray(allbits[o:o + n])
        fid = ids[o:o + n]
        fp = prompts[o:o + n]
        o += n
        np.save(out_dir / "eager_rec_tail.npy", bits)
        meta = {"model": MODEL, "tail": first, "torch": torch.__version__, "T": T, "N": n,
                "prompt_ids": [p["id"] for p in fp], "field": a.field, "prompts_file": str(f),
                "token_ids_sha256": hashlib.sha256(np.array(fid, dtype=np.int64).tobytes()).hexdigest(),
                "array_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
                "builder": "cache_any.py (port of cue-size-law-8b cache.py: streamed, layer-major, batch 1, bf16)",
                "seconds_total": round(time.time() - t0, 1)}
        json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
        print("wrote", out_dir, bits.shape, meta["array_sha256"], flush=True)


if __name__ == "__main__":
    main()
