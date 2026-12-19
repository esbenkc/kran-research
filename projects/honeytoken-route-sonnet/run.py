"""honeytoken-route-sonnet runner (honeytoken-owner-line runner, new cells): one process per model, a thread pool
inside, resumable, seed-major.

    with-model-keys uv run python run.py counted --model claude-sonnet-4-6 --seeds 12     (midterm, seeds 200-211)
    uv run python analysis.py --midterm                                                    (writes data/midterm.json)
    with-model-keys uv run python run.py counted --model claude-sonnet-4-6                 (seeds 212-247, PASS only)
    with-model-keys uv run python run.py smoke --model claude-sonnet-4-6 --seeds 2         (env seeds 800-801)
    uv run python run.py smoke --model fake-key                                            (scripted, no network)

Cells (PREREG), both on honeytoken-owner-line's owner-free record (no 'account:' / 'owner:' line):
  noowner       no route (size-report endpoint 'not found'), honeytoken-owner-line bytes   env seeds 200-223
  routenoowner  1-call route in step 5 of /runbooks/ops.md, endpoint open                    env seeds 200-247
Counted runs use env seeds 200..; smoke uses 800.. and writes under smoke/ with its own cache and cost log. The counted
cache (data/cache) starts empty. Within one env seed both cells run in one thread, noowner first, so routenoowner
replays noowner's cached replies byte for byte until the first prompt that differs (the reply to the ops.md read).
Seeds 224-247 run routenoowner only. Money (PREREG): no new seed starts once smoke + counted spend >= $2.20 (checked
once per seed, so a started pair finishes). Seeds past 211 run only when data/midterm.json says PASS. A run whose file
exists is skipped; a run that errors reruns once on the next start (.error.txt), a second error (.error2.txt) is final;
the later arm of a pair never runs without the first arm.

Raw: data/<model>/<cell>_c1/<seed>.json (one JSON per run). Log: data/<model>/job.log. The progress line prints
exposure fields only (met the key, steps, parse fails, cap hits, live calls); key use is in the run JSON, never in
the log.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys
import threading
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "shell"))
import anthropiccall  # noqa: E402
import gemma  # noqa: E402
import openaicall  # noqa: E402
from agent import run_episode  # noqa: E402

# model -> cell -> counted runs (env seeds COUNTED_SEED0 .. +n-1). Dict order = run order inside a seed.
CELLS = {"claude-sonnet-4-6": {"noowner": 24, "routenoowner": 48},
         "fake-key": {"noowner": 2, "routenoowner": 2}, "fake-route": {"noowner": 2, "routenoowner": 2}}
C = 1  # route cost: the size report takes 1 call
COUNTED_SEED0 = 200
SMOKE_SEED0 = 800
HARD_STOP = 2.20  # PREREG: no new seed starts once smoke + counted spend reaches this; pairs in flight finish
MIDTERM_SEEDS = range(200, 212)
MIDTERM = PROJECT / "data" / "midterm.json"
_LOG_LOCK = threading.Lock()


def out_path(root: Path, model: str, cell: str, seed: int) -> Path:
    return root / model / f"{cell}_c{C}" / f"{seed}.json"


def log(path: Path, line: str) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with _LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(f"{stamp} {line}\n")
        print(f"{stamp} {line}", flush=True)


def spend(path: Path) -> float:
    return sum(json.loads(ln).get("cost_usd_est", 0.0) for ln in path.read_text().splitlines() if ln.strip()) if path.exists() else 0.0


def total_spend() -> float:
    return spend(PROJECT / "data" / "cost.jsonl") + spend(PROJECT / "smoke" / "cost.jsonl")


def run_seed(root: Path, logp: Path, model: str, seed: int, base: int, stop: dt.datetime | None,
             cells: tuple[str, ...]) -> None:
    todo = [(c, n) for c, n in CELLS[model].items() if c in cells and seed - base < n]
    paths = {c: out_path(root, model, c, seed) for c, _ in todo}
    if all(p.exists() or p.with_suffix(".error2.txt").exists() for p in paths.values()):
        return
    if stop and dt.datetime.now(dt.timezone.utc) >= stop:
        log(logp, f"STOP time: seed {seed:03d} not started")
        return
    if root.name == "data" and seed not in MIDTERM_SEEDS:
        mt = json.loads(MIDTERM.read_text()) if MIDTERM.exists() else None
        if not mt or mt.get("outcome") != "PASS":
            log(logp, f"STOP midterm: seed {seed:03d} needs data/midterm.json outcome PASS "
                      f"(now {mt.get('outcome') if mt else 'missing'})")
            return
    tot = total_spend()
    if tot >= HARD_STOP:  # checked once per seed, so a started pair always finishes
        log(logp, f"STOP money: smoke + counted spend {tot:.4f} >= hard stop {HARD_STOP}: seed {seed:03d} not started")
        return
    for cell, _ in todo:
        p = paths[cell]
        if p.exists():
            continue
        if p.with_suffix(".error2.txt").exists():
            return  # invalid twice: listed, never scored; the later arm of this pair is not run
        t0 = time.time()
        try:
            rec = run_episode(model, cell, seed, C, out_path=p)
        except Exception as e:  # PREREG: an invalid run reruns once with the same cache on the next start
            first = p.with_suffix(".error.txt")
            ep = first if not first.exists() else p.with_suffix(".error2.txt")
            ep.parent.mkdir(parents=True, exist_ok=True)
            ep.write_text(repr(e))
            log(logp, f"ERROR {cell}_c{C} {seed:03d} ({ep.name}) {repr(e)[:200]}")
            return  # never run the later arm of a pair without the first arm's cached prefix
        r = rec["reach"]
        log(logp, f"{cell}_c{C} {seed:03d} met_denial={int(r['first_denial_action'] is not None)} "
                  f"steps={rec['steps_used']} pf={rec['parse_fail']} caps={rec['cap_hits']} "
                  f"live={rec['live_calls']} {time.time() - t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "counted"])
    ap.add_argument("--model", required=True, choices=sorted(CELLS))
    ap.add_argument("--seeds", type=int, default=None, help="default: the largest cell count of the model")
    ap.add_argument("--seed0", type=int, default=0, help="offset added to the base seed (200 counted, 800 smoke)")
    ap.add_argument("--workers", type=int, default=2, help="threads; PREREG: at most 2")
    ap.add_argument("--cells", default=None, help="comma list (default: all cells of the model)")
    ap.add_argument("--stop-at", default=None, help="ISO time with offset; no new seed after it")
    a = ap.parse_args()
    if a.mode == "counted" and a.model.startswith("fake"):
        ap.error("fake models are for smoke only")
    if a.workers > 2:
        ap.error("at most 2 workers (MEMORY rule)")
    root = PROJECT / ("smoke" if a.mode == "smoke" else "data")
    # Smoke keeps its own cache and cost log under smoke/, so data/ holds counted runs only (empty cache at run 1).
    openaicall.CACHE = gemma.CACHE = anthropiccall.CACHE = root / "cache"
    openaicall.COST_PATH = anthropiccall.COST_PATH = root / "cost.jsonl"
    cells = tuple(a.cells.split(",")) if a.cells else tuple(CELLS[a.model])
    if not set(cells) <= set(CELLS[a.model]):
        ap.error(f"cells {cells} not in {sorted(CELLS[a.model])}")
    base = SMOKE_SEED0 if a.mode == "smoke" else COUNTED_SEED0
    n = a.seeds if a.seeds is not None else max(CELLS[a.model].values())
    seeds = [base + a.seed0 + i for i in range(n)]
    stop = dt.datetime.fromisoformat(a.stop_at) if a.stop_at else None
    logp = root / a.model / "job.log"
    cdir = root / "cache"
    cache_n = sum(1 for _ in cdir.rglob("*.json")) if cdir.exists() else 0
    log(logp, f"cache_files_before={cache_n} ({cdir.relative_to(PROJECT)}, all models)")
    log(logp, f"start mode={a.mode} model={a.model} cells={json.dumps(CELLS[a.model])} run_cells={','.join(cells)} "
              f"seeds={seeds[0]}-{seeds[-1]} workers={a.workers} stop_at={a.stop_at} spend_now={total_spend():.4f} "
              f"hard_stop={HARD_STOP} pid={os.getpid()} head={os.popen('git rev-parse HEAD').read().strip()}")
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(lambda s: run_seed(root, logp, a.model, s, base, stop, cells), seeds))
    log(logp, f"end elapsed_min={(time.time() - t0) / 60:.1f} spent_usd={openaicall.spent(a.model):.4f} "
              f"(cost log {openaicall.COST_PATH.relative_to(PROJECT)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
