# Collect Figure 1's inputs from the project's real files and apply the frozen example rule (README.md).
# Usage: python3 collect.py <out fig1_data.json>      Env: PROJ=<project dir> (default: parent of this folder)
#   results/analysis.json      grid, llc, loss, skills, thr, base, top, events, cp_llc, cp_loss, h_llc, h_loss, p_llc
#   data/evals/ckpt/<i>.json   per-instance eval records (evals.py sweep): items[{task, doc_id, label, ll, pred, correct}]
#   data/ai2/prompts/<stem>.jsonl.zst   Ai2's olmo-eval requests (context, continuations) by doc_id
import json
import os
import re
import subprocess
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
P = Path(os.environ.get("PROJ") or D.parent)
A = json.load(open(P / "results/analysis.json"))
TASKS = ["sciq:mc", "arc_easy:mc", "naturalqs:mc", "squad:mc", "arc_challenge:mc", "jeopardy:mc", "socialiqa:mc",
         "basic_skills_arithmetic:rc"]  # PREREG section 1 / 2(4) list order (ties)
N = 39


def full(t):  # analysis.json may key tasks with or without the ':mc'/':rc' suffix
    m = [k for k in TASKS if k == t or k.split(":")[0] == t]
    assert len(m) == 1, t
    return m[0]


def tkey(t, d):
    return next(k for k in d if full(k) == t)


steps = {g["i"]: g["step"] for g in A["grid"]}
assert sorted(steps) == list(range(N)), "analysis grid must be indices 0..38"
events = [{"task": full(e["task"]), "e": e["i"]} for e in A["events"]]
base = {full(k): v for k, v in A["base"].items()}
top = {full(k): v for k, v in A["top"].items()}

# (a) task: among tasks with an event, largest Ai2 gain on the scored docs; ties: list order. No event: largest gain.
cands = sorted({e["task"] for e in events}) or TASKS
task = max(cands, key=lambda t: (top[t] - base[t], -TASKS.index(t)))
ev = {e["task"]: e["e"] for e in events}
e = ev.get(task)
bi, ai = (e - 1, e + 2) if e is not None else (0, N - 1)

ck = {i: json.load(open(P / f"data/evals/ckpt/{i}.json")) for i in sorted({0, bi, ai, N - 1})}
for i, r in ck.items():
    assert r["index"] == i


def items(i):
    return [it for it in ck[i]["items"] if it["task"] == task]


order = [it["doc_id"] for it in items(0)]  # subsample order (evals.py subsample: rng(0) choice order)
assert len(order) == 125 and all([it["doc_id"] for it in items(i)] == order for i in ck)
by = {i: {it["doc_id"]: it for it in items(i)} for i in ck}
# (c) item: first doc wrong at BEFORE, right at AFTER and right at index 38; prefer wrong at index 0 too
ok = [d for d in order if not by[bi][d]["correct"] and by[ai][d]["correct"] and by[N - 1][d]["correct"]]
pref = [d for d in ok if not by[0][d]["correct"]]
doc = (pref or ok)[0]
assert by[bi][doc]["label"] == by[ai][doc]["label"]

stem = next(p.name[:-len(".jsonl.zst")] for p in (P / "data/ai2/prompts").glob("*.jsonl.zst")
            if p.name.startswith(task.replace(":", "_") + "_"))
raw = subprocess.run(["zstdcat", str(P / f"data/ai2/prompts/{stem}.jsonl.zst")], capture_output=True, text=True,
                     check=True).stdout
req = next(r for r in map(json.loads, raw.splitlines()) if r["doc_id"] == doc)
ctx, conts = req["request"]["context"], req["request"]["continuations"]
assert req["label"] == by[ai][doc]["label"]
if task.endswith(":rc"):  # arithmetic: few-shot lines 'a + b = c', then the question line
    lines = [x for x in ctx.split("\n") if x.strip()]
    shots, q = lines[-4:-1], lines[-1]
    choices = [c.strip() for c in conts]
else:  # multiple choice: last 'Question: ... A. .. D. ..\nAnswer:' block
    blk = ctx.rsplit("Question:", 1)[1]
    shots, q = [], "Question:" + blk
    opts = dict(re.findall(r"^\s*([A-Z])\.\s*(.+)$", blk, re.M))
    choices = [f"{c.strip()}. {opts.get(c.strip(), '')}".strip() for c in conts]


def series(rows, key="value"):
    d = {r["i"]: r[key] for r in rows}
    return [d[i] for i in range(N)]


sk = A["skills"][tkey(task, A["skills"])]
out = {
    "mock": bool(A.get("mock")),
    "steps": [steps[i] for i in range(N)],
    "task": {"name": task, "acc": series(sk, "acc"), "thr": A["thr"][tkey(task, A["thr"])], "e": e, "n": 125},
    "events": events,
    "llc": series(A["llc"], "mean"), "loss": series(A["loss"]),
    "cp_llc": A["cp_llc"], "cp_loss": A["cp_loss"], "H_llc": A["h_llc"], "H_loss": A["h_loss"], "p": A["p_llc"],
    "status": A.get("status"),
    "example": {"doc_id": doc, "stem": stem, "shots": shots, "q": q, "choices": choices, "gold": req["label"],
                "before": {"idx": bi, "pred": by[bi][doc]["pred"]}, "after": {"idx": ai, "pred": by[ai][doc]["pred"]},
                "wrong_at_0": not by[0][doc]["correct"], "n_ok": len(ok)},
    "sources": {"analysis": "results/analysis.json", "evals": [f"data/evals/ckpt/{i}.json" for i in ck],
                "prompt": f"data/ai2/prompts/{stem}.jsonl.zst doc_id {doc}"},
}
for i in ck:  # our accuracy in analysis.json must equal the per-instance file
    assert abs(out["task"]["acc"][i] - sum(it["correct"] for it in items(i)) / 125) < 1e-9, i
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("ok", task, "e", e, "doc", doc, "before", bi, "after", ai, "candidates", len(ok))
