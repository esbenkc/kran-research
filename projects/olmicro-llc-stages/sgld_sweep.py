"""J2 SGLD sweep (Bruno). PREREG 2(2)-2(3): the ONE selected setting (data/calib/selected.json: eps, gamma; nbeta
82.06; 300 steps, burn-in 100, 200 kept) on every grid index 0..38, chain seeds 0, 1, 2 on batch seed 0.
Settling: halves of the kept draws within 2% of lambda_hat; a failing walk is rerun ONCE at twice the length
(600 steps, burn-in 200, same setting and seed); a second failure fails the gate.
Writes data/llc/<idx>.json (every per-step loss of every walk, L0, stats, dmax), resumable per index.

Usage: uv run python sgld_sweep.py --cache CKPT_DIR [--batch-seed 0 --chains 0,1,2 --tag main] [--only 0,1]
"""
from __future__ import annotations

import argparse
import json
import threading
import time

import torch

import olm

CAL = olm.HERE / "data" / "calib" / "selected.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--batch-seed", type=int, default=0)
    ap.add_argument("--chains", default="0,1,2")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--only", default="")
    ap.add_argument("--reported-row", action="store_true",
                    help="gate failed: run as a reported row (Felix #35085 G2, Tove #35086/#35089)")
    ap.add_argument("--stop", default="", help="HH:MM local: start no new index after this (Felix #35122: 18:00)")
    ap.add_argument("--min-free", type=int, default=0, help="pause while memory_pressure free %% < this (Vera #35123)")
    ap.add_argument("--no-rerun", action="store_true", help="Tove #35117 (2): log halves gaps, no 2x reruns")
    a = ap.parse_args()
    sel = json.loads(CAL.read_text())
    assert sel["gate_pass"] or a.reported_row, "RRR gate did not pass: only --reported-row walks (PREREG 2(3))"
    pick = sel["selected"] or sel["fallback"]
    eps, gamma = pick["eps"], pick["gamma"]
    nb, steps, burn = sel["nbeta"], sel["steps"], sel["burn"]
    assert abs(nb - olm.NBETA) < 1e-9 and steps == 300 and burn == 100
    chains = [int(x) for x in a.chains.split(",")]
    out = olm.HERE / "data" / "llc" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    tok = olm.tokenizer()
    ids0, used0 = olm.batch(tok, 0)
    ids, used = (ids0, used0) if a.batch_seed == 0 else olm.batch(tok, a.batch_seed, skip_docs=set(used0))
    model = olm.build_model()
    revs = dict(olm.grid())
    # Kasper #35118 / Felix #35122: even indices first, then odd, so a stop leaves a complete 2,000-step sub-grid
    order = [int(x) for x in a.only.split(",")] if a.only else list(range(0, 39, 2)) + list(range(1, 39, 2))
    todo = [i for i in order if not (out / f"{i}.json").exists()]
    pre = {}

    def prefetch(i):
        pre[i] = olm.fetch(revs[i], a.cache)
    th = None
    import subprocess
    for k, i in enumerate(todo):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        if a.stop and datetime.now(ZoneInfo("Europe/Copenhagen")).strftime("%H:%M") >= a.stop:   # CET, not host tz
            print(f"[{time.strftime('%H:%M:%S')}] STOP time {a.stop} reached before idx {i}", flush=True)
            break
        while a.min_free:
            fr = int(subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip()
                     .splitlines()[-1].split(":")[-1].strip().rstrip("%"))
            if fr >= a.min_free:
                break
            print(f"[{time.strftime('%H:%M:%S')}] memory free {fr}% < {a.min_free}%: pause 30 s", flush=True)
            time.sleep(30)
        t0 = time.time()
        if th is not None:
            th.join()
        if i not in pre:
            prefetch(i)
        path, sha = pre[i]
        if k + 1 < len(todo):
            th = threading.Thread(target=prefetch, args=(todo[k + 1],)); th.start()
        olm.load_into(model, path)
        tail = olm.Tail(model, ids)
        walks = []
        for sd in chains:
            tw = time.time()
            L0, losses, dmax = tail.sgld(eps, gamma, nb, steps, sd)
            st = olm.llc_stats(L0, losses, nb, burn)
            w = {"seed": sd, "steps": steps, "burn": burn, "L0": L0, "losses": losses, "dmax": dmax, **st,
                 "seconds": time.time() - tw, "rerun": None}
            if not st["settled"] and not a.no_rerun:
                L0r, lr, dr = tail.sgld(eps, gamma, nb, 2 * steps, sd)
                sr = olm.llc_stats(L0r, lr, nb, 2 * burn)
                w["rerun"] = {"steps": 2 * steps, "burn": 2 * burn, "L0": L0r, "losses": lr, "dmax": dr, **sr}
            walks.append(w)
        final = [(w["rerun"] or w) for w in walks]
        rec = {"index": i, "revision": revs[i], "commit": sha, "tag": a.tag, "batch_seed": a.batch_seed,
               "batch_docs": used, "eps": eps, "gamma": gamma, "nbeta": nb, "L0_full": tail.full_logits_loss,
               "lambda": [f["lambda_hat"] for f in final], "settled": [f["settled"] for f in final],
               "mps_driver_gb": torch.mps.driver_allocated_memory() / 1e9 if olm.DEV == "mps" else None,
               "walks": walks, "seconds": time.time() - t0}
        tmp = out / f"{i}.json.part"
        tmp.write_text(json.dumps(rec))
        tmp.rename(out / f"{i}.json")
        print(f"[{time.strftime('%H:%M:%S')}] {a.tag} idx {i} {revs[i]} L0 {rec['L0_full']:.4f} lambda "
              + " ".join(f"{x:.2f}" for x in rec["lambda"]) + " settled " + "".join("y" if s else "N" for s in rec["settled"])
              + " gaps " + " ".join(f"{w['settle_gap']:.3f}" for w in walks)
              + f" dmax {max(w['dmax'] for w in walks):.3g} ({rec['seconds']:.0f}s, mps {rec['mps_driver_gb']:.2f} GB)",
              flush=True)
        del tail


if __name__ == "__main__":
    main()
