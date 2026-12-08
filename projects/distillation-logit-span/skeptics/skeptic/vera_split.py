"""Vera: rebuild the doc split from the stated rule and check HELD/TRAIN/SPAN are disjoint.
Rule (Bruno #40041, PREREG s.3): pile-10k docs in default_rng(1208).permutation order; SPAN = first docs
filling 100x512 rows, HELD = next docs filling 100x512, TRAIN = next 4,000 docs; blank-line join."""
import json, numpy as np, pandas as pd
from transformers import AutoTokenizer

D = "/Users/esben/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data/tokens/"
HUB = "/Users/esben/.cache/huggingface/hub/"
meta = json.load(open(D + "data_meta.json"))
df = pd.read_parquet(HUB + meta["source"])
texts = df["text"].tolist()
perm = np.random.default_rng(1208).permutation(len(texts))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

span_ids = meta["span_doc_ids"]; held_ids = meta["held_doc_ids"]
print("n docs", len(texts), "span == perm[:59]", span_ids == perm[:59].tolist(),
      "held == perm[59:122]", held_ids == perm[59:122].tolist())
train_ids = perm[122:122 + 4000]
print("disjoint held/train", not set(held_ids) & set(train_ids.tolist()),
      "held/span", not set(held_ids) & set(span_ids))

held_tok = np.load(D + "held_tokens.npy"); held_doc = np.load(D + "held_doc.npy")
train_tok = np.load(D + "train_tokens.npy")
print("shapes", held_tok.shape, held_doc.shape, train_tok.shape, "held doc set == meta", set(np.unique(held_doc).tolist()) == set(held_ids))

# my own packing: tokenize each doc, concatenate with the tokens of a blank line between docs
def pack(ids, nrows):
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    toks, docs = [], []
    for j, d in enumerate(ids):
        t = tok(texts[d], add_special_tokens=False)["input_ids"]
        if j: toks += sep; docs += [d] * len(sep)
        toks += t; docs += [d] * len(t)
        if nrows and len(toks) >= nrows * 512: break
    return np.array(toks), np.array(docs)

ht, hd = pack(held_ids, 100)
n = held_tok.size
print("my held tokens == build (flat, first n)", np.array_equal(ht[:n], held_tok.reshape(-1)),
      "doc ids equal", np.array_equal(hd[:n], held_doc.reshape(-1)) if hd.size >= n else "short")
if not np.array_equal(ht[:n], held_tok.reshape(-1)):
    k = int(np.argmax(ht[:n] != held_tok.reshape(-1)))
    print("first mismatch at", k, ht[k - 3:k + 3], held_tok.reshape(-1)[k - 3:k + 3])
# leakage check: does any 32-token window of HELD occur in TRAIN? (hash windows)
def windows(a, w=32):
    a = a.reshape(-1)
    return {hash(a[i:i + w].tobytes()) for i in range(0, a.size - w, 16)}
hw = windows(held_tok); tw = windows(train_tok, 32)
tw_all = {hash(train_tok.reshape(-1)[i:i + 32].tobytes()) for i in range(0, train_tok.size - 32)}
print("held 32-token windows found in train:", len(hw & tw_all), "of", len(hw))
