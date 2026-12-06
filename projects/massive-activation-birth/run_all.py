"""Measure every frozen-grid checkpoint of every series in ONE GPU job (Bruno), in step order across series, as the
prefetcher delivers them. Writes data/<series>/<rev>.json + .npz. Disk rule: after rev_k of a series is measured,
the checkpoint of rev_{k-1} is deleted unless R crosses 100 between them (birth endpoints stay for the skeptic) or
it is the series' end checkpoint (zeroing row).

usage: python run_all.py --ckpts DIR [--series pythia-seed1 pythia-seed2 pythia-seed3 pythia-seed0 olmicro]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import ma

PY_GRID = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000,
           48000, 64000, 96000, 143000]
OLM_GRID = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 161186]
OLM_DENSE = [s for s in list(range(0, 10001, 1000)) + [12000, 14000, 16000, 20000, 24000, 28000, 32000, 40000, 48000,
                                                        64000, 80000, 96000, 112000, 128000, 144000, 161186]
             if s not in OLM_GRID]
# scoring priority (Felix #35854, Tove #35851): Pythia seeds 1-3, Olmicro coarse, Olmicro dense, then seed 0
PRIO = {"pythia-seed1": 0, "pythia-seed2": 0, "pythia-seed3": 0, "olmicro": 1, "olmicro-dense": 2, "pythia-seed0": 3}


def revs(series):
    if series == "olmicro-dense":
        return [f"stage1-step{s:07d}" for s in OLM_DENSE]
    if series == "olmicro":
        return [f"stage1-step{s:07d}" for s in OLM_GRID]
    return [f"step{s}" for s in PY_GRID]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--series", nargs="+", default=["pythia-seed1", "pythia-seed2", "pythia-seed3", "pythia-seed0",
                                                     "olmicro"])
    ap.add_argument("--batch1", action="store_true", help="also measure the control batch (slow on a busy box)")
    a = ap.parse_args()
    models, ids = {}, {}
    todo = [(i, s, r) for s in a.series for i, r in enumerate(revs(s))]
    done = {}
    while todo:
        ready = []
        born = any(json.loads(q.read_text())["R"] > 100 for q in (ma.HERE / "data" / "olmicro").glob("*.json")
                   if not q.name.endswith(".batch1.json")) if (ma.HERE / "data" / "olmicro").exists() else False
        for i, s, r in todo:
            if s == "olmicro-dense" and not born:          # dense grid only once Olmicro crosses 100 (PREREG 2(1))
                continue
            kind = "olmicro" if s.startswith("olmicro") else "pythia"
            fn = "model.safetensors" if kind == "olmicro" else "pytorch_model.bin"
            sd = "olmicro" if kind == "olmicro" else s
            out = ma.HERE / "data" / sd / f"{r}.json"
            p = Path(a.ckpts) / sd / r / fn
            if out.exists() or p.exists():
                ready.append((i, s, r, kind, p, out))
        if not ready:
            time.sleep(15)
            continue
        # Pythia first (the status rests on it), then earliest grid index across series
        i, s, r, kind, p, out = min(ready, key=lambda x: (PRIO[x[1]], x[0], a.series.index(x[1])))
        todo.remove((i, s, r))
        if not out.exists():
            if kind not in models:
                repo = ma.OLM if kind == "olmicro" else ma.PYS[1]
                models[kind] = ma.Arch(kind, ma.build(kind, repo))
                ids[kind] = ma.load_batch(kind)
                ids[kind + "1"] = ma.load_batch(kind, "batch1")
            arch = models[kind]
            t0 = time.time()
            ma.load_weights(arch.m, kind, p)
            res, arr = ma.measure(arch, ids[kind], chunk=4 if kind == "olmicro" else 8)
            if a.batch1:
                r1, _ = ma.measure(arch, ids[kind + "1"], chunk=4 if kind == "olmicro" else 8)
                res["batch1"] = {k: r1[k] for k in ("R", "R_layer", "R_lstar", "F", "F_layer", "P", "P_layer",
                                                    "loss", "argmax", "F_layer_abs", "P_layer_abs")}
            meta = json.loads((p.parent / "meta.json").read_text()) if (p.parent / "meta.json").exists() else {}
            repo = ma.OLM if kind == "olmicro" else ma.PYS[int(s.split("seed")[1])]
            res.update({"series": "olmicro" if kind == "olmicro" else s, "repo": repo, "rev": r, "commit": meta.get("commit"),
                        "step": int(r.split("step")[1]), "sec": round(time.time() - t0, 1),
                        "batch_sha256": (ma.HERE / "data" / "batch.sha256").read_text().split()[0]})
            if ma.DEV == "mps":
                res["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out.with_suffix(".npz"), **arr)
            out.write_text(json.dumps(res))
            print(f"{s} {r} R={res['R']:.1f} (layer {res['R_lstar']}) F={res['F']:.4f} P={res['P']:.4f} "
                  f"L={res['loss']:.3f} {res['sec']}s mps={res.get('mps_driver_gb')}", flush=True)
        R = json.loads(out.read_text())["R"]
        prev = done.get(s)
        if prev is not None:
            pr, pR, pp = prev
            crossed = (pR <= 100 < R)
            if not crossed and pp.exists() and not pr.endswith(("step143000", "step0161186")):
                if not getattr(main, "keep_" + s + pr, False):
                    os.remove(pp)
            if crossed:
                setattr(main, "keep_" + s + r, True)
        done[s] = (r, R, p)


if __name__ == "__main__":
    main()
