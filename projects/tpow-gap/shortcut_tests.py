"""Bit-exact CPU tests of three exact-rewrite ideas for TPoW-v1 (report-only, not in the status).

Every rewrite computes the full tpow-v1 MLP a different way and must give the same 16-byte unit digests as the
independent NumPy reference (tpow.fast reference/tpow_ref.py at fdb2f20) on the KAT seed, including the SPEC.md
known answers D_0 and D_{2^40}. Costs are counted in dense-equivalent tensor-core passes on Hopper (sm_90a):
dense INT8 wgmma = 1 pass; 2:4-sparse INT8 wgmma runs at 2x the dense rate (0.5 pass per sparse GEMM); there is no
INT4 wgmma, so an int4-range operand still costs one INT8 pass.

    uv run python projects/tpow-gap/shortcut_tests.py   # writes results/shortcut_tests.json
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REF = HERE / "data" / "raw" / "_tpow" / "reference"
sys.path.insert(0, str(REF))
import tpow_ref as ref  # noqa: E402

P = dict(d=4096, hidden_layers=4, e=64, h=32, m=16)
SEED = bytes(range(32))
KAT = {0: "76940d52e4c2dee62232ba4f782491b6", 1 << 40: "ed42cc1266050c5ae1f5157b816645d6"}  # SPEC.md:150-151
UNITS = [0, 1, 2, 3, 4294967301, 1 << 40]


def inputs(unit: int) -> np.ndarray:
    m, e = P["m"], P["e"]
    return np.frombuffer(ref.stream_bytes(SEED, 0x58000000, unit * m * (e // 32), m * e), dtype=np.int8).reshape(m, e)


def digest(unit: int, y: np.ndarray) -> str:
    msg = b"tpow/v1D" + SEED + struct.pack("<Q", unit) + y.astype(np.int8).tobytes()
    return hashlib.sha256(msg).digest()[:16].hex()


def run(unit, layers, matmul):
    """Forward pass with a pluggable exact product c = x @ W^T; returns (digest, list of activations)."""
    x = inputs(unit)
    acts = []
    for l, (w, b) in enumerate(layers):
        c = matmul(l, x.astype(np.int64), w)
        x = ref.q(c, b[None, :])
        acts.append(x)
    return digest(unit, x), acts


def dense(l, x, w):
    return x @ w.T


def nibble_split(l, x, w):
    # x = 16*hi + lo with lo in [0, 15], hi in [-8, 7]: two int4-range GEMMs, exact.
    lo = x & 15
    hi = (x - lo) // 16
    assert hi.min() >= -8 and hi.max() <= 7 and lo.min() >= 0 and lo.max() <= 15
    return 16 * (hi @ w.T) + lo @ w.T


def split_24(w: np.ndarray):
    """W = Wa + Wb, each with at most 2 nonzeros in every aligned group of 4 along K (2:4 structured sparsity)."""
    g = w.reshape(w.shape[0], -1, 4)
    wa = g.copy()
    wa[:, :, 2:] = 0
    wb = g - wa
    return wa.reshape(w.shape), wb.reshape(w.shape)


def main() -> None:
    t0 = time.time()
    layers = ref.generate(P, SEED)
    t_gen = time.time() - t0
    splits = {l: split_24(w) for l, (w, _) in enumerate(layers)}
    for wa, wb in splits.values():  # 2:4 property check
        for part in (wa, wb):
            nz = (part.reshape(part.shape[0], -1, 4) != 0).sum(axis=2)
            assert nz.max() <= 2

    def sparse(l, x, w):
        wa, wb = splits[l]
        return x @ wa.T + x @ wb.T

    rows = []
    hist = np.zeros((len(layers), 256), dtype=np.int64)
    for u in UNITS:
        ref_d = ref.unit_digest(P, SEED, layers, u).hex()
        d0, acts = run(u, layers, dense)
        d1, _ = run(u, layers, nibble_split)
        d2, _ = run(u, layers, sparse)
        for l, a in enumerate(acts):
            hist[l] += np.bincount(a.view(np.uint8).ravel(), minlength=256)
        rows.append(dict(unit=u, reference=ref_d, dense=d0, nibble_split=d1, sparse_24=d2, kat=KAT.get(u),
                         all_equal=len({ref_d, d0, d1, d2}) == 1 and (u not in KAT or KAT[u] == ref_d)))

    alphabet = []
    for l in range(len(layers)):
        h = hist[l]
        pr = h / h.sum()
        ent = float(-(pr[pr > 0] * np.log2(pr[pr > 0])).sum())
        alphabet.append(dict(layer=l, samples=int(h.sum()), distinct_values=int((h > 0).sum()), entropy_bits=ent,
                             max_count_ratio=float(h.max() / h.mean())))

    out = dict(
        units=UNITS, seed=SEED.hex(), t_generate_s=t_gen, t_total_s=time.time() - t0, digests=rows,
        all_bit_exact=all(r["all_equal"] for r in rows), activation_alphabet=alphabet,
        ideas=[
            dict(idea="small-alphabet table methods (Four Russians / mailman) need activations from a small alphabet",
                 test="value histogram of every layer's output over the tested rows", cost_passes=None,
                 verdict="activations use all 256 int8 values at ~8.0 bits; table savings are at most "
                         f"log_256(4096) = {math.log(4096, 256):.2f}x in scalar adds and cannot use tensor cores"),
            dict(idea="4-bit digit split of activations (x = 16 hi + lo)", test="bit-exact digests", cost_passes=2.0,
                 verdict="exact; costs 2 dense INT8 passes on Hopper (no INT4 wgmma): 2x slower"),
            dict(idea="2:4-sparse split of weights (W = Wa + Wb)", test="bit-exact digests", cost_passes=1.0,
                 verdict="exact; 2 sparse GEMMs at 2x rate = 1 dense pass plus extra operand traffic: no gain"),
        ],
    )
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "shortcut_tests.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(r["unit"], r["reference"], "equal" if r["all_equal"] else "MISMATCH", r["kat"] or "")
    for a in alphabet:
        print(a)
    print("all bit-exact:", out["all_bit_exact"], f"({out['t_total_s']:.1f} s)")


if __name__ == "__main__":
    main()
