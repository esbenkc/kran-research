"""J1 evaluation sweep (Bruno). PREREG 2(1), 2(2) rivals, 2(3) evaluation gate inputs, 2(4) skill scores.

For every grid checkpoint (indices 0..38 and 39 = stage2-step0038147) it writes data/evals/ckpt/<idx>.json:
  per task x scored doc: native id, gold, per-choice log-likelihood, our prediction, correct;
  the loss rival l(i) = L(w0) on batch 0 (and batch 1, control row); ||w0|| of layers 8+9 (weight-norm row).
Scoring = olmo-eval 'accuracy:logprob': for each continuation, the summed log-probability of its tokens after the
context (context and continuation tokenized separately, no BOS); prediction = argmax; correct = pred == label.

Usage: uv run python evals.py ai2      (download Ai2 prompts + per-instance predictions for the 8 tasks)
       uv run python evals.py sweep --cache CKPT_DIR [--only 0,39]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import olm

BUCKET = "https://huggingface.co/buckets/allenai/olmicro-evaluations/resolve"
TASKS = [  # PREREG section 1 / 2(4): the 8 tasks with Ai2 gain >= 0.15, in PREREG order
    ("sciq:mc", "sciq_mc_olmo3base_d391e6"),
    ("arc_easy:mc", "arc_easy_mc_olmo3base_e43363"),
    ("naturalqs:mc", "naturalqs_mc_olmo3base_bc1366"),
    ("squad:mc", "squad_mc_olmo3base_bc0b03"),
    ("arc_challenge:mc", "arc_challenge_mc_olmo3base_4f14e4"),
    ("jeopardy:mc", "jeopardy_mc_olmo3base_70bb7b"),
    ("socialiqa:mc", "socialiqa_mc_olmo3base_cc5730"),
    ("basic_skills_arithmetic:rc", "basic_skills_arithmetic_rc_olmo3base_f9755e"),
]
NDOCS = 125
AI2 = olm.HERE / "data" / "ai2"
OUT = olm.HERE / "data" / "evals" / "ckpt"


def _zst_lines(path):
    import zstandard
    return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8").read().splitlines()


def _get(url, dest):
    import urllib.request
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def cmd_ai2(a):
    for _, stem in TASKS:
        _get(f"{BUCKET}/prompts/{stem}-requests.jsonl.zst", AI2 / "prompts" / f"{stem}.jsonl.zst")
        for stage in ("pretrain", "midtrain"):
            _get(f"{BUCKET}/runs/olmicro-275m-base__{stage}/qa_likelihood/predictions/{stem}-predictions.jsonl.zst",
                 AI2 / stage / f"{stem}.jsonl.zst")
    print("ok")


def subsample(stem):
    """PREREG 2(4): 125 documents per task, chosen with numpy default_rng(0) from the sorted doc ids."""
    reqs = [json.loads(x) for x in _zst_lines(AI2 / "prompts" / f"{stem}.jsonl.zst")]
    by = {}
    for r in reqs:
        by.setdefault(r["doc_id"], []).append(r)
    ids = sorted(by)
    sel = np.random.default_rng(0).choice(len(ids), NDOCS, replace=False)
    out = []
    for i in sel:
        rs = by[ids[i]]
        assert len(rs) == 1
        out.append(rs[0])
    return out


def ai2_instances(stem, stage):
    return {json.loads(x)["doc_id"]: json.loads(x) for x in _zst_lines(AI2 / stage / f"{stem}.jsonl.zst")}


def prepare(tok):
    items = []
    for task, stem in TASKS:
        for r in subsample(stem):
            req = r["request"]
            ctx = tok(req["context"], add_special_tokens=False)["input_ids"]
            conts = [tok(c, add_special_tokens=False)["input_ids"] for c in req["continuations"]]
            items.append({"task": task, "stem": stem, "doc_id": r["doc_id"], "native_id": r["native_id"],
                          "label": r["label"], "ctx": ctx, "conts": conts})
    return items


@torch.no_grad()
def score(model, items):
    """Same arithmetic as before; the log-likelihoods stay on the device until the end (one sync per checkpoint
    instead of one per item), so the GPU is not left idle between items."""
    dev_ll = []
    for it in items:
        ctx, conts = it["ctx"], it["conts"]
        if all(len(c) == 1 for c in conts):
            x = torch.tensor([ctx], device=olm.DEV)
            lp = F.log_softmax(model(input_ids=x, logits_to_keep=1, use_cache=False).logits[0, -1].float(), -1)
            dev_ll.append(torch.stack([lp[c[0]] for c in conts]))
        else:
            parts = []
            for c in conts:
                x = torch.tensor([ctx + c[:-1]], device=olm.DEV)
                lg = model(input_ids=x, logits_to_keep=len(c), use_cache=False).logits[0].float()
                lp = F.log_softmax(lg, -1)
                parts.append(sum(lp[j, t] for j, t in enumerate(c)))
            dev_ll.append(torch.stack(parts))
    host = [v.cpu().tolist() for v in dev_ll]
    res = []
    for it, ll in zip(items, host):
        pred = int(np.argmax(ll))
        res.append({"task": it["task"], "doc_id": it["doc_id"], "native_id": it["native_id"], "label": it["label"],
                    "ll": ll, "pred": pred, "correct": int(pred == it["label"])})
    return res


def cmd_sweep(a):
    OUT.mkdir(parents=True, exist_ok=True)
    tok = olm.tokenizer()
    items = prepare(tok)
    b0, used0 = olm.batch(tok, 0)
    b1, used1 = olm.batch(tok, 1, skip_docs=set(used0))
    model = olm.build_model()
    g = olm.grid()
    order = [i for i, _ in g]
    if a.only:
        order = [int(x) for x in a.only.split(",")]
    else:   # gate checkpoints first, then the curve in index order
        order = [0, 39] + [i for i in order if i not in (0, 39)]
    revs = dict(g)
    # Vera #35177 / Kasper #35176: indices listed in logs/recheck_idx.txt are first re-scored with THIS scorer into
    # data/evals/recheck/<idx>.json (same format), to diff against the stored data/evals/ckpt/<idx>.json.
    rq = olm.HERE / "logs" / "recheck_idx.txt"
    if rq.exists():
        rdir = OUT.parent / "recheck"
        rdir.mkdir(exist_ok=True)
        for i in [int(x) for x in rq.read_text().split()]:
            if (rdir / f"{i}.json").exists():
                continue
            path, sha = olm.fetch(revs[i], a.cache)
            olm.load_into(model, path)
            t1 = time.time()
            rows = score(model, items)
            acc = {task: float(np.mean([r["correct"] for r in rows if r["task"] == task])) for task, _ in TASKS}
            (rdir / f"{i}.json").write_text(json.dumps({"index": i, "revision": revs[i], "commit": sha, "acc": acc,
                                                        "scorer": "f0d4823bc (one sync per checkpoint)",
                                                        "seconds_score": time.time() - t1, "items": rows}))
            print(f"[{time.strftime('%H:%M:%S')}] RECHECK idx {i} written ({time.time() - t1:.0f}s)", flush=True)
    todo = [i for i in order if not (OUT / f"{i}.json").exists()]
    pre = {}

    def prefetch(i):
        try:
            pre[i] = olm.fetch(revs[i], a.cache)
        except Exception as e:   # noqa: BLE001
            pre[i] = e
    th = None
    for k, i in enumerate(todo):
        t0 = time.time()
        if th is not None:
            th.join()
        if i not in pre:
            prefetch(i)
        if isinstance(pre[i], Exception):
            raise pre[i]
        path, sha = pre[i]
        if k + 1 < len(todo):
            th = threading.Thread(target=prefetch, args=(todo[k + 1],)); th.start()
        olm.load_into(model, path)
        t1 = time.time()
        rows = score(model, items)
        acc = {}
        for task, _ in TASKS:
            v = [r["correct"] for r in rows if r["task"] == task]
            acc[task] = float(np.mean(v))
        with torch.no_grad():
            def ce(ids):
                ids = ids.to(olm.DEV)
                lg = model(input_ids=ids, use_cache=False).logits
                return float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(), ids[:, 1:].reshape(-1)))
            l0, l1 = ce(b0), ce(b1)
            wn = float(torch.sqrt(sum((p.detach().cpu().double() ** 2).sum()
                                      for L in olm.TAIL for p in model.model.layers[L].parameters())))
        rec = {"index": i, "revision": revs[i], "commit": sha, "acc": acc, "loss_batch0": l0, "loss_batch1": l1,
               "wnorm_tail": wn, "batch0_docs": used0, "batch1_docs": used1, "seconds_score": time.time() - t1,
               "mps_driver_gb": torch.mps.driver_allocated_memory() / 1e9 if olm.DEV == "mps" else None,
               "items": rows}
        tmp = OUT / f"{i}.json.part"
        tmp.write_text(json.dumps(rec))
        tmp.rename(OUT / f"{i}.json")
        print(f"[{time.strftime('%H:%M:%S')}] idx {i} {revs[i]} loss0 {l0:.4f} "
              + " ".join(f"{t.split(':')[0][:8]}={v:.3f}" for t, v in acc.items())
              + f" ({time.time() - t0:.0f}s, mps {rec['mps_driver_gb']:.2f} GB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("ai2")
    s = sp.add_parser("sweep"); s.add_argument("--cache", required=True); s.add_argument("--only", default="")
    a = ap.parse_args()
    {"ai2": cmd_ai2, "sweep": cmd_sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
