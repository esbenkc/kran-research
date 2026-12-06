"""Rows on checkpoints still on disk (Bruno; PREREG 2(7), DEVIATIONS 15:25). No status weight.

For one series:
  batch 1    the control batch (default_rng(1), disjoint documents) on the birth endpoints t1, t2 and the end
             checkpoint -> data/<series>/<rev>.batch1.json
  fp32 check on the end checkpoint: R with an fp32 median (full fp32 residual) vs the stored R (fp16 median)
  writer     on the end checkpoint: every sub-block write (mixer, MLP) at the top-8 |h| tokens; the first sub-block
             whose write lifts the massive coordinate above 100 x the layer median -> results/writer_<series>.json

usage: python endpoints.py --series pythia-seed1 --ckpts DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import ma
import score


@torch.no_grad()
def r_fp32(arch, ids, chunk):
    """R per layer with an exact fp32 median (keeps the full fp32 residual on the CPU)."""
    res = {}

    def hk(l):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            res.setdefault(l, []).append(o.detach().float().abs().cpu())
        return h
    hs = [b.register_forward_hook(hk(l)) for l, b in enumerate(arch.blocks)]
    for s in range(0, ids.shape[0], chunk):
        arch.m(input_ids=ids[s:s + chunk].to(ma.DEV), use_cache=False, logits_to_keep=1)
    for h in hs:
        h.remove()
    out = []
    for l in range(len(arch.blocks)):
        a = torch.cat(res.pop(l)).flatten()
        out.append(float(a.max() / a.median()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--ckpts", required=True)
    a = ap.parse_args()
    s = a.series
    kind = "olmicro" if s == "olmicro" else "pythia"
    grid = score.OLM_COARSE if kind == "olmicro" else score.PY_GRID
    rows = score.load(s, grid)
    R = [r["R"] if r else None for r in rows]
    have = [i for i, r in enumerate(R) if r is not None]
    B = score.birth([R[i] for i in have])
    revs = []
    if B is not None:
        revs += [score.rev_name(s, grid[have[B]]), score.rev_name(s, grid[have[B + 1]])]
    end = score.rev_name(s, score.END_STEP[kind])
    revs.append(end)
    fn = "model.safetensors" if kind == "olmicro" else "pytorch_model.bin"
    arch = ma.Arch(kind, ma.build(kind, ma.OLM if kind == "olmicro" else ma.PYS[1]))
    ids0, ids1 = ma.load_batch(kind), ma.load_batch(kind, "batch1")
    chunk = 4 if kind == "olmicro" else 8
    rep = {"series": s, "revs": revs}
    for rev in dict.fromkeys(revs):
        p = Path(a.ckpts) / s / rev / fn
        if not p.exists():
            rep[rev] = "checkpoint not on disk"
            continue
        ma.load_weights(arch.m, kind, p)
        r1, _ = ma.measure(arch, ids1, chunk=chunk)
        keep = ("R", "R_layer", "R_lstar", "F", "F_layer", "P", "P_layer", "loss", "argmax", "F_layer_abs")
        (ma.HERE / "data" / s / f"{rev}.batch1.json").write_text(json.dumps({k: r1[k] for k in keep}))
        rep[rev] = {"batch1_R": r1["R"], "batch1_F": r1["F"]}
        if rev == end:
            stored = json.loads((ma.HERE / "data" / s / f"{rev}.json").read_text())
            exact = r_fp32(arch, ids0, chunk)
            rep["fp32_check"] = {"R_layer_fp32": exact, "R_layer_stored": stored["R_layer"],
                                 "max_rel_diff": max(abs(x - y) / x for x, y in zip(exact, stored["R_layer"]))}
            w, arr = ma.measure(arch, ids0, chunk=chunk, writes=True)
            l0 = next((l for l, r in enumerate(w["R_layer"]) if r > 100), int(np.argmax(w["R_layer"])))
            k0 = w["argmax"][l0]
            dim = k0["dim"]
            # the argmax token of layer l0 if it is among the saved top-8 tokens, else the saved token with the
            # largest |h| on that dim at l0
            t = next((i for i, tt in enumerate(w["top_tokens"]) if tt["seq"] == k0["seq"] and tt["pos"] == k0["pos"]),
                     int(np.argmax(np.abs(arr["top_res"][l0, :, dim]))))
            med = np.array(w["median_abs"])
            steps = []
            h_prev = None
            for l in range(len(arch.blocks)):
                mix, mlp = float(arr["top_wr_mixer"][l, t, dim]), float(arr["top_wr_mlp"][l, t, dim])
                h = float(arr["top_res"][l, t, dim])
                steps.append({"layer": l, "type": w["types"][l], "mixer_write": mix, "mlp_write": mlp, "h_after": h,
                              "h_over_median": abs(h) / med[l]})
            first = next((st for st in steps if st["h_over_median"] > 100), None)
            if first is not None:
                l = first["layer"]
                before = abs(steps[l - 1]["h_after"]) if l > 0 else 0.0
                # which write moved the coordinate more at that layer (Pythia: parallel; Olmicro: mixer then MLP)
                first["writer"] = "mixer" if abs(first["mixer_write"]) >= abs(first["mlp_write"]) else "mlp"
                first["h_before_over_median"] = before / med[l]
            tt = w["top_tokens"][t]
            rep["writer"] = {"l0": l0, "token": tt["token"], "seq": tt["seq"], "pos": tt["pos"], "dim": dim,
                             "argmax_token_l0": k0,
                             "steps": steps, "first_over_100": first, "top_tokens": w["top_tokens"]}
    (ma.HERE / "results").mkdir(exist_ok=True)
    (ma.HERE / "results" / f"endpoints_{s}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "writer"}, indent=1)[:2000])
    if "writer" in rep:
        print("writer", rep["writer"]["first_over_100"])


if __name__ == "__main__":
    main()
