"""Data prep: train a 4096-token byte-level BPE on TinyStories and write uint16 token files.

Usage: python prep.py --train PARQUET --val PARQUET --out DATA_DIR
Writes tokenizer.json, train.bin, val.bin, public.bin (a disjoint slice of the train shard
kept away from model training: this is the attacker's 'public text'), and prep.json.
"""
import argparse, json, hashlib
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--val", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--vocab", type=int, default=4096)
ap.add_argument("--n_public_stories", type=int, default=20000)
a = ap.parse_args()

import os
os.makedirs(a.out, exist_ok=True)
train_txt = pq.read_table(a.train).column("text").to_pylist()
val_txt = pq.read_table(a.val).column("text").to_pylist()
# split: last n_public stories of the shard = attacker public text, never seen in training
public_txt = train_txt[-a.n_public_stories:]
train_txt = train_txt[:-a.n_public_stories]

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=["<|eos|>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(train_txt[:100000], trainer=trainer)
tok.save(f"{a.out}/tokenizer.json")
eos = tok.token_to_id("<|eos|>")


def enc(texts, path):
    ids = []
    for i in range(0, len(texts), 2000):
        for e in tok.encode_batch(texts[i:i + 2000]):
            ids.extend(e.ids)
            ids.append(eos)
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(path)
    return len(arr), hashlib.sha256(arr.tobytes()).hexdigest()


info = {"vocab": tok.get_vocab_size(), "eos": eos}
for name, txt in [("train", train_txt), ("val", val_txt), ("public", public_txt)]:
    n, h = enc(txt, f"{a.out}/{name}.bin")
    info[name] = {"stories": len(txt), "tokens": n, "sha256": h}
    print(name, info[name], flush=True)
json.dump(info, open(f"{a.out}/prep.json", "w"), indent=1)
