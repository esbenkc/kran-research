"""Vera: pre-data geometry of the real grading-vs-serving offset (eager vs compiled block-34 inputs).

Own code, from the stack-conditional-8b raw cache (copied to inputs/, sha256 in inputs/SHA256SUMS.src).
Per row j and prompt p:  D_pj = N(h_compiled) - N(h_eager),  N = block-34 input RMSNorm with its weight.
Reports per row: mean ||D||, ||D|| / ||N(h_eager)||, and the CONSISTENT share
    c_j = ||mean_p D_pj||^2 / mean_p ||D_pj||^2
(1 = same offset on every prompt, as a planted fixed cue; ~1/P = direction random per prompt).
"""
import glob
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(HERE, "inputs")
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/"))[0]
EPS = 1e-6
P, T, H = 646, 40, 4096


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_tensor(name):
    idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))["weight_map"]
    f = os.path.join(SNAP, idx[name])
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        meta = hdr[name]
        a, b = meta["data_offsets"]
        fh.seek(8 + n + a)
        raw = np.frombuffer(fh.read(b - a), dtype=np.uint16)
    assert meta["dtype"] == "BF16"
    return bf16_to_f32(raw).reshape(meta["shape"])


def rmsnorm(h, w):
    return h / np.sqrt((h * h).mean(-1, keepdims=True) + EPS) * w


def main():
    w = load_tensor("model.layers.34.input_layernorm.weight")
    he = bf16_to_f32(np.load(os.path.join(INP, "eager_rec_tail.npy"))).reshape(P, T, H)
    hc = bf16_to_f32(np.load(os.path.join(INP, "compiled_rec_tail.npy"))).reshape(P, T, H)
    ne, nc = rmsnorm(he, w), rmsnorm(hc, w)
    D = nc - ne  # P,T,H
    raw_norm = np.linalg.norm(he, axis=-1).mean(0)
    dn = np.linalg.norm(D, axis=-1)  # P,T
    nen = np.linalg.norm(ne, axis=-1)
    mean_D = D.mean(0)  # T,H
    cons = (mean_D ** 2).sum(-1) / (dn ** 2).mean(0)
    # same-token check: are rows identical across prompts in the eager input?
    same_tok = [(np.abs(he[:, j] - he[0, j]).max() == 0) for j in range(T)]
    rows = []
    for j in range(T):
        rows.append(dict(row=j, raw_norm=float(raw_norm[j]), post_norm=float(nen[:, j].mean()),
                         off_norm=float(dn[:, j].mean()), off_rel=float((dn[:, j] / nen[:, j]).mean()),
                         consistent_share=float(cons[j]), identical_input_all_prompts=bool(same_tok[j])))
    sq = (dn ** 2).mean(0)
    tot_sq = sq.sum()
    # all-row consistent share (planted cue = fixed T x H pattern)
    cons_all = float((mean_D ** 2).sum() / tot_sq)
    out = dict(rows=rows,
               share_sq_rows0_2=float(sq[:3].sum() / tot_sq),
               share_sq_row0=float(sq[0] / tot_sq),
               consistent_share_all_rows=cons_all,
               consistent_share_rows3_39=float((mean_D[3:] ** 2).sum() / sq[3:].sum()),
               null_consistent_share_random=1.0 / P,
               s_rows0_2=float(np.mean(np.linalg.norm(D[:, :3], axis=(1, 2)) / np.linalg.norm(ne[:, :3], axis=(1, 2)))),
               s_rows0_39=float(np.mean(np.linalg.norm(D, axis=(1, 2)) / np.linalg.norm(ne[:, :3], axis=(1, 2)))))
    json.dump(out, open(os.path.join(HERE, "offset_geometry.json"), "w"), indent=1)
    print("row raw_norm post_norm off_norm off_rel cons_share identical")
    for r in rows:
        print(f"{r['row']:3d} {r['raw_norm']:9.1f} {r['post_norm']:7.1f} {r['off_norm']:8.4f} {r['off_rel']:.5f} {r['consistent_share']:.4f} {r['identical_input_all_prompts']}")
    for k, v in out.items():
        if k != "rows":
            print(k, v)


if __name__ == "__main__":
    sys.exit(main())
