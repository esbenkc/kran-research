"""Vera: Ai2's own per-instance accuracy for the 8 frozen tasks at stage1-final and stage2-final.

Checks that Ai2's instance accuracy == (argmax of summed log-lik == label), and gives the full-set accuracy per task
(compare with metrics.json). acc_on(docs) gives Ai2's accuracy on any doc subset (the 125-doc subsample).
"""
import io
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).parent / "data" / "ai2"
TASKS = {
    "sciq": "sciq_mc_olmo3base_d391e6",
    "arc_easy": "arc_easy_mc_olmo3base_e43363",
    "naturalqs": "naturalqs_mc_olmo3base_bc1366",
    "squad": "squad_mc_olmo3base_bc0b03",
    "arc_challenge": "arc_challenge_mc_olmo3base_4f14e4",
    "jeopardy": "jeopardy_mc_olmo3base_70bb7b",
    "socialiqa": "socialiqa_mc_olmo3base_cc5730",
    "basic_skills_arithmetic": "basic_skills_arithmetic_rc_olmo3base_f9755e",
}


def load(stage, task):
    import zstandard
    raw = (D / f"{stage}__{TASKS[task]}.jsonl.zst").read_bytes()
    txt = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read().decode()
    out = {}
    for line in txt.splitlines():
        r = json.loads(line)
        ll = np.array([m["sum_logits"] for m in r["model_output"]])
        out[r["doc_id"]] = {
            "native_id": r["native_id"],
            "label": r["label"],
            "ll": ll,
            "mine": float(int(np.argmax(ll)) == r["label"]),
            "ai2": float(r["instance_metrics"]["accuracy"]["logprob"]),
        }
    return out


def acc_on(recs, docs):
    return float(np.mean([recs[d]["ai2"] for d in docs]))


if __name__ == "__main__":
    for t in TASKS:
        row = [t]
        for st in ("pretrain", "midtrain"):
            r = load(st, t)
            agree = np.mean([v["mine"] == v["ai2"] for v in r.values()])
            row.append(f"{st}: n={len(r)} acc={np.mean([v['ai2'] for v in r.values()]):.3f} argmax-agree={agree:.4f}")
        print(" | ".join(row))
