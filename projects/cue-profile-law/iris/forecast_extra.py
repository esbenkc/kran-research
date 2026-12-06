"""Pre-data add-on to forecast.py (numpy only, <1.5 GB): arm M and the plain-law sizes of every arm.

M = the real offset's train-mean raw direction per row (h_on = h_eager + mean_train(h_compiled - h_eager)), all 40 rows.
Uses a34/a35 and the planted yardsticks K34/K35 from forecast.json (same formula, zero fitted parameters).
Plain-law size of a cue = ||N(h_on) - N(h)||_F over ALL rows / ||N(h)||_F over rows 0-2, mean over the 64 dev prompts.
Run: python3 forecast_extra.py   (reads the parent cache in place, read-only)
"""
import glob
import json
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAR = os.path.expanduser("~/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b")
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/"))[0]
LAW = lambda s: 24.0 * (s / 0.05469) ** -0.956  # noqa: E731


def bf(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def gamma34():
    name = "model.layers.34.input_layernorm.weight"
    idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))["weight_map"]
    with open(os.path.join(SNAP, idx[name]), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        meta = json.loads(fh.read(n))[name]
        a, b = meta["data_offsets"]
        fh.seek(8 + n + a)
        return bf(np.frombuffer(fh.read(b - a), dtype=np.uint16)).reshape(meta["shape"])


def N(h, w, eps=1e-6):
    return h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * w


def main():
    f = json.load(open(os.path.join(HERE, "forecast.json")))
    a34, a35 = np.array(f["a34"]), np.array(f["a35"])
    K34, K35 = f["planted_K34"], f["planted_K35"]
    w = gamma34()
    meta = json.load(open(os.path.join(PAR, "raw/cache/base/meta.json")))
    split = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(os.path.join(PAR, "raw/prompts.jsonl"))}
    sp = {s: [i for i, p in enumerate(meta["prompt_ids"]) if split[p] == s] for s in ("train", "dev")}
    E = np.load(os.path.join(PAR, "raw/cache/base/eager_rec_tail.npy"), mmap_mode="r")
    C = np.load(os.path.join(PAR, "raw/cache/base/compiled_rec_tail.npy"), mmap_mode="r")
    tr = sorted(sp["train"])
    mbar = (bf(C[tr]) - bf(E[tr])).mean(0)  # 40 x 4096
    he, hc = bf(E[sp["dev"]]), bf(C[sp["dev"]])
    ne = N(he, w)
    y = np.linalg.norm(ne[:, :3], axis=(1, 2))

    def fc(m):
        A34, A35 = np.sqrt((a34 ** 2 * m).sum()), np.sqrt((a35 ** 2 * m).sum())
        return {"T34": float(LAW(A34 / K34)), "T35": float(LAW(A35 / K35))}

    dM = N(he + mbar[None], w) - ne
    dR = N(hc, w) - ne
    mM = (dM.astype(np.float64) ** 2).sum(-1).mean(0)
    sM = float((np.linalg.norm(dM, axis=(1, 2)) / y).mean())
    sR = float((np.linalg.norm(dR, axis=(1, 2)) / y).mean())
    sR02 = float((np.linalg.norm(dR[:, :3], axis=(1, 2)) / y).mean())
    out = {
        "M_train_mean_offset": {**fc(mM), "s_all_rows": sM, "T_plain_law_all_rows": float(LAW(sM)),
                                "share_of_real_sq": float(mM.sum() / (dR.astype(np.float64) ** 2).sum(-1).mean(0).sum())},
        "real_s_all_rows": sR, "T_plain_law_real_all_rows": float(LAW(sR)),
        "real_s_rows0_2": sR02, "T_plain_law_rows0_2": float(LAW(sR02)),
    }
    json.dump(out, open(os.path.join(HERE, "forecast_extra.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
