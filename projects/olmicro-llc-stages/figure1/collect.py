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
PREVIEW = os.environ.get("PREVIEW") == "1"
if (P / "results/analysis.json").exists():
    A = json.load(open(P / "results/analysis.json"))
else:  # layout preview only: real eval files where they exist, mock curves; gen.py refuses it without PREVIEW=1
    assert PREVIEW, "results/analysis.json missing"
    sys.path.insert(0, str(D))
    from preview_analysis import preview
    A = preview(P)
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

LAST = N - 1 if (P / f"data/evals/ckpt/{N - 1}.json").exists() or not PREVIEW else 39  # preview: 38,147 stands in
ck = {i: json.load(open(P / f"data/evals/ckpt/{i}.json")) for i in sorted({0, bi, ai, LAST})}
for i, r in ck.items():
    assert r["index"] == i


def items(i):
    return [it for it in ck[i]["items"] if it["task"] == task]


order = [it["doc_id"] for it in items(0)]  # subsample order (evals.py subsample: rng(0) choice order)
assert len(order) == 125 and all([it["doc_id"] for it in items(i)] == order for i in ck)
by = {i: {it["doc_id"]: it for it in items(i)} for i in ck}
# (c) item: first doc wrong at BEFORE, right at AFTER and right at index 38; prefer wrong at index 0 too
ok = [d for d in order if not by[bi][d]["correct"] and by[ai][d]["correct"] and by[LAST][d]["correct"]]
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


def series(rows, key="value"):  # None where the grid has no point (even sub-grid LLC)
    d = {r["i"]: r[key] for r in rows}
    return [d.get(i) for i in range(N)]


sk = A["skills"][tkey(task, A["skills"])]
out = {
    "mock": bool(A.get("mock")),
    "steps": [steps[i] for i in range(N)],
    "task": {"name": task, "acc": series(sk, "acc"), "thr": A["thr"][tkey(task, A["thr"])], "e": e, "n": 125},
    "events": events,
    "llc": series(A["llc"], "mean"), "loss": series(A["loss"]),
    "cp_llc": A["cp_llc"], "cp_loss": A["cp_loss"], "H_llc": A["h_llc"], "H_loss": A["h_loss"], "p": A["p_llc"],
    "hmax": series(A["hmax"]) if A.get("hmax") else None, "cp_hmax": A.get("cp_hmax"), "H_hmax": A.get("h_hmax"),
    "r_llc_hmax_diffs": A.get("r_llc_hmax_diffs"),
    "status": A.get("status"), "grid_step": A.get("hit_window", 1),
    "example": {"doc_id": doc, "stem": stem, "shots": shots, "q": q, "choices": choices, "gold": req["label"],
                "before": {"idx": bi, "pred": by[bi][doc]["pred"]}, "after": {"idx": ai, "pred": by[ai][doc]["pred"]},
                "wrong_at_0": not by[0][doc]["correct"], "n_ok": len(ok)},
    "sources": {"analysis": "results/analysis.json", "evals": [f"data/evals/ckpt/{i}.json" for i in ck],
                "prompt": f"data/ai2/prompts/{stem}.jsonl.zst doc_id {doc}"},
}
for i in ck:
    if i == 39:
        continue
    # our accuracy in analysis.json must equal the per-instance file
    assert abs(out["task"]["acc"][i] - sum(it["correct"] for it in items(i)) / 125) < 1e-9, i
# known-answer test: data/calib/rrr_grid.json (27 walks) and selected.json (the setting used on Olmicro)
G = json.load(open(P / "data/calib/rrr_grid.json"))
S = json.load(open(P / "data/calib/selected.json"))
u = S["selected"] or S["fallback"]
key = lambda g, c: f"{g:g}/{c:g}"
curves, kept = {}, {}
for r in G["rows"]:
    k = key(r["gamma"], r["c"])
    curves.setdefault(k, []).append([b * G["nbeta"] / G["lambda_true"] for b in r["trace_block10"]])
    kept.setdefault(k, []).append(1 + r["rel_err"])
mean = lambda vs: [sum(x) / len(x) for x in zip(*vs)]
assert all(len(v) == 3 for v in kept.values()) and len(kept) == 9
out["calib"] = {"true": G["lambda_true"], "n_params": G["n_params"], "steps": G["steps"], "burn": G["burn"], "block": 10,
                "used": key(u["gamma"], u["c"]), "curves": {k: mean(v) for k, v in curves.items()},
                "kept": {k: sum(v) / 3 for k, v in kept.items()}, "gate_pass": S["gate_pass"],
                "settled": sum(r["settled"] for r in G["rows"])}
assert abs(out["calib"]["kept"][out["calib"]["used"]] - 1 - u["mean_rel_err"]) < 1e-9
out["sources"]["calib"] = ["data/calib/rrr_grid.json", "data/calib/selected.json"]
# Vera's reported row (not a gate input): the same setting walked 10x longer; "reached it" needs steps 2,000-3,000 >= 0.95
LONG = Path(os.environ.get("VERA_LONG") or P / "skeptics/skeptic/vera_rrr_walk_g100_c0.03_s1_T3000.json")
if LONG.exists():
    v = json.load(open(LONG))
    assert key(v["gamma"], v["c"]) == out["calib"]["used"] and v["steps"] == 3000
    late = sum(v["blocks10"][200:]) / 100 * G["nbeta"] / G["lambda_true"]
    assert late >= 0.95, late
    out["calib"]["long"] = {"late_share": late, "rel_err": v["rel_err"], "gap": v["gap"], "file": str(LONG.name)}
    out["sources"]["calib_long"] = f"skeptics/skeptic/{LONG.name} (Vera, reported row)"
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("ok", task, "e", e, "doc", doc, "before", bi, "after", ai, "candidates", len(ok))
