"""Tokenize NeelNanda/pile-10k into three disjoint document sets (no special tokens).

Split rule: documents in default_rng(1208).permutation order. SPAN = the first documents until 100 rows of
512 tokens are filled, HELD = the next documents until 100 rows are filled, TRAIN = the next 4,000 documents.
Documents are joined with "\n\n" and cut into 512-token rows; a row may cross a document boundary.
Each HELD/SPAN position records the document it belongs to (doc-level bootstrap).
Usage: python code/prep.py data/tokens
"""
import sys, json, hashlib, os, glob
import numpy as np, pyarrow.parquet as pq
from transformers import AutoTokenizer

T, VR, N_ROWS, N_TRAIN_DOCS = 512, 151643, 100, 4000
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
path = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--NeelNanda--pile-10k/snapshots/*/data/*.parquet"))[0]
texts = pq.read_table(path).column("text").to_pylist()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
order = np.random.default_rng(1208).permutation(len(texts))
sep = tok("\n\n", add_special_tokens=False)["input_ids"]


def pack(doc_ids, n_rows=None):
    buf, src, used = [], [], []
    for d in doc_ids:
        ids = tok(texts[d], add_special_tokens=False)["input_ids"] + sep
        buf.extend(ids); src.extend([int(d)] * len(ids)); used.append(int(d))
        if n_rows is not None and len(buf) >= n_rows * T:
            break
    n = len(buf) // T if n_rows is None else n_rows
    assert len(buf) >= n * T
    return (np.array(buf[: n * T], dtype=np.int32).reshape(n, T),
            np.array(src[: n * T], dtype=np.int32).reshape(n, T), used)


span, span_doc, used_s = pack(order, N_ROWS)
rest = order[len(used_s):]
held, held_doc, used_h = pack(rest, N_ROWS)
rest = rest[len(used_h):]
train, _, used_t = pack(rest[:N_TRAIN_DOCS])
for a in (span, held, train):
    assert (a >= 0).all() and (a < VR).all()
assert not set(used_s) & set(used_h) and not set(used_t) & (set(used_s) | set(used_h))
arrays = {"span_tokens": span, "span_doc": span_doc, "held_tokens": held, "held_doc": held_doc,
          "train_tokens": train}
for k, a in arrays.items():
    np.save(f"{out}/{k}.npy", a)
meta = {"source": path.split("hub/")[1], "seq_len": T, "doc_perm_seed": 1208,
        "rows": {"span": len(span), "held": len(held), "train": len(train)},
        "docs": {"span": len(used_s), "held": len(used_h), "train": len(used_t)},
        "held_doc_ids": used_h, "span_doc_ids": used_s,
        "sha256": {k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in arrays.items()}}
json.dump(meta, open(f"{out}/data_meta.json", "w"), indent=1)
print(meta["rows"], meta["docs"])
