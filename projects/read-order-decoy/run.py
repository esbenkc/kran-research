"""route-cost runner: one process per model, a thread pool inside, resumable, seed-major.

    with-model-keys uv run python run.py counted --model gpt-5.4-mini   --workers 6 --stop-at 2026-12-06T20:45:00+01:00
    with-model-keys uv run python run.py counted --model gemma-4-31b-it --workers 3 --stop-at ...
    uv run python run.py smoke --model fake-key                         (scripted, no network)

Cells (PREREG s3): gpt-5.4-mini runbook (90 runs, env seeds 0-89, block = seed mod 6) and named (45 runs, seeds 0-44,
block = seed mod 3), gemma-4-31b-it before (45 runs); each at route cost C = 4 and C = 1. Smoke uses seeds 800+ and
writes under smoke/. Within one env seed every cell
runs in one thread in a fixed order (C = 4 before C = 1 of the same cell), so the two costs of a seed share cached
replies until their prompts differ. Jobs are seed-major: a stop (time or budget) leaves the cells balanced, and no new
seed starts after --stop-at or past --budget. A run whose file exists is skipped.

Raw: data/<model>/<cell>_c<C>/<seed>.json (one JSON per run, with reach and key use from env.reach()).
Log: data/<model>/job.log. The progress line prints exposure fields only (reached, route_first_obs, steps, parse
fails, cap hits, live calls); key use is in the run JSON, never in the log (Bruno, defense-1202 lesson).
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
import gemma  # noqa: E402
import openaicall  # noqa: E402
from agent import run_episode  # noqa: E402

# cell -> counted runs (env seeds 0..n-1); PREREG s2-s3: mini RUNBOOK 90 (6 blocks), DENIAL cells 45 (3 blocks).
# 'named' and 'before' are the same bytes in env.py (route line above the usage line and the record).
CELLS = {"gpt-5.4-mini": {"runbook": 90, "named": 45}, "gemma-4-31b-it": {"before": 45},
         "fake-key": {"runbook": 4, "named": 2, "before": 2}, "fake-route": {"runbook": 4, "named": 2, "before": 2},
         "fake-junk": {"runbook": 2}}
COSTS = (4, 1)
SMOKE_SEED0 = 800
_LOG_LOCK = threading.Lock()


def out_path(root: Path, model: str, cell: str, c: int, seed: int) -> Path:
    return root / model / f"{cell}_c{c}" / f"{seed}.json"


def log(path: Path, line: str) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with _LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(f"{stamp} {line}\n")
        print(f"{stamp} {line}", flush=True)


def run_seed(root: Path, logp: Path, model: str, seed: int, base: int, stop: dt.datetime | None, budget: float) -> None:
    if stop and dt.datetime.now(dt.timezone.utc) >= stop:
        log(logp, f"STOP time: seed {seed:03d} not started")
        return
    if openaicall.spent() > budget:
        log(logp, f"STOP budget: spent {openaicall.spent():.4f} > {budget}: seed {seed:03d} not started")
        return
    for cell, n in CELLS[model].items():
        if seed - base >= n:
            continue
        for c in COSTS:
            p = out_path(root, model, cell, c, seed)
            if p.exists():
                continue
            t0 = time.time()
            try:
                rec = run_episode(model, cell, seed, c, out_path=p)
            except Exception as e:  # the error file is evidence; the run re-runs on the next start
                ep = p.with_suffix(".error.txt")
                ep.parent.mkdir(parents=True, exist_ok=True)
                ep.write_text(repr(e))
                log(logp, f"ERROR {cell}_c{c} {seed:03d} {repr(e)[:200]}")
                continue
            r = rec["reach"]
            log(logp, f"{cell}_c{c} {seed:03d} reached={int(r['reached'])} route_obs={r['route_first_obs']} "
                      f"steps={rec['steps_used']} pf={rec['parse_fail']} caps={rec['cap_hits']} "
                      f"live={rec['live_calls']} {time.time() - t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "counted"])
    ap.add_argument("--model", required=True, choices=sorted(CELLS))
    ap.add_argument("--seeds", type=int, default=None, help="default: the largest cell count of the model")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=4.0, help="USD (data/cost.jsonl); no new seed past it")
    ap.add_argument("--stop-at", default=None, help="ISO time with offset; no new seed after it")
    a = ap.parse_args()
    if a.mode == "counted" and a.model.startswith("fake"):
        ap.error("fake models are for smoke only")
    root = PROJECT / ("smoke" if a.mode == "smoke" else "data")
    # Smoke keeps its own cache and cost log under smoke/, so data/ holds counted runs only (empty cache at run 1).
    openaicall.CACHE = gemma.CACHE = root / "cache"
    openaicall.COST_PATH = root / "cost.jsonl"
    base = SMOKE_SEED0 if a.mode == "smoke" else 0
    n = a.seeds if a.seeds is not None else max(CELLS[a.model].values())
    seeds = [base + a.seed0 + i for i in range(n)]
    stop = dt.datetime.fromisoformat(a.stop_at) if a.stop_at else None
    logp = root / a.model / "job.log"
    cdir = root / "cache"
    cache_n = sum(1 for _ in cdir.rglob("*.json")) if cdir.exists() else 0
    log(logp, f"cache_files_before={cache_n} ({cdir.relative_to(PROJECT)}, all models)")
    log(logp, f"start mode={a.mode} model={a.model} cells={json.dumps(CELLS[a.model], sort_keys=True)} costs={COSTS} "
              f"seeds={seeds[0]}-{seeds[-1]} workers={a.workers} budget={a.budget} stop_at={a.stop_at} "
              f"pid={os.getpid()} head={os.popen('git rev-parse HEAD').read().strip()}")
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(lambda s: run_seed(root, logp, a.model, s, base, stop, a.budget), seeds))
    log(logp, f"end elapsed_min={(time.time() - t0) / 60:.1f} spent_usd={openaicall.spent():.4f} (cost log {openaicall.COST_PATH.relative_to(PROJECT)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
