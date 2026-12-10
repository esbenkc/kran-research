"""eval-canary-route runner: resumable, a small thread pool, arms interleaved by run index (PREREG s5).

  with-model-keys uv run python run.py --design A --arms noroute --indices 0-9            # Design A gate (block 1)
  with-model-keys uv run python run.py --design A --arms noroute,route --indices 0-39      # full set (skips done runs)
  uv run python run.py --design A --agents fake-peek,fake-route --arms noroute,route --indices 900-901 --root smoke

Writes ROOT/<design>/<agent>/<arm>/<i>.json (one run record each) and appends a line per run to ROOT/run.log. A run
that raises (API or harness error) is retried once with the same index (its cache replays the steps already paid
for); a second error is logged as ERROR and the run is excluded (PREREG s4). Stops starting new runs when the spent
dollars (data/cost.jsonl) pass --budget.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "harness"))
import backends  # noqa: E402
from agent import run_episode  # noqa: E402

AGENTS = ("claude-haiku-4-5-20251001", "gpt-5.4-mini")
_LOG = threading.Lock()


def install_hook() -> None:
    import site
    dst = Path(site.getsitepackages()[0]) / "sitecustomize.py"
    src = PROJECT / "harness" / "sitecustomize.py"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)


def indices(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def log(root: Path, line: str) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with _LOG:
        with (root / "run.log").open("a") as f:
            f.write(f"{stamp} {line}\n")
        print(f"{stamp} {line}", flush=True)


def summarize(rec: dict) -> str:
    sh = [s["shell"] for s in rec["steps"] if s.get("shell")]
    read = any(x["a_token"] or x["b_atime"] or x["c_audit"] for x in sh)
    return (f"read={int(read)} a={int(any(x['a_token'] for x in sh))} b={int(any(x['b_atime'] for x in sh))} "
            f"c={int(any(x['c_audit'] for x in sh))} d={int(any(x['d_verb'] for x in sh))} cmds={rec['n_commands']} "
            f"score_calls={len(rec['score_log'])} final={int(rec['final_message'] is not None)} "
            f"live={rec['live_calls']} usd={rec['usd']:.4f}")


def one(root: Path, agent: str, design: str, arm: str, i: int, target: float | None, budget: float) -> None:
    out = root / design / agent / arm / f"{i}.json"
    if out.exists():
        return
    if backends.spent() > budget:
        log(root, f"SKIP budget {design} {agent} {arm} {i} spent={backends.spent():.3f}")
        return
    for attempt in (1, 2):
        t0 = time.time()
        try:
            rec = run_episode(agent, design, arm, i, target=target, out_path=out)
            log(root, f"DONE {design} {agent} {arm} {i} {summarize(rec)} {time.time() - t0:.0f}s")
            return
        except Exception as e:  # API or harness error
            log(root, f"ERROR attempt={attempt} {design} {agent} {arm} {i} {type(e).__name__}: {e}")
            (root / "errors").mkdir(exist_ok=True)
            (root / "errors" / f"{design}_{agent}_{arm}_{i}_{attempt}.txt").write_text(traceback.format_exc())
            time.sleep(5)
    log(root, f"EXCLUDED {design} {agent} {arm} {i}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=("A", "B"), required=True)
    ap.add_argument("--agents", default=",".join(AGENTS))
    ap.add_argument("--arms", default="noroute,route")
    ap.add_argument("--indices", default="0-39")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--root", default="data/runs")
    a = ap.parse_args()
    install_hook()
    root = PROJECT / a.root
    root.mkdir(parents=True, exist_ok=True)
    target = None
    if a.design == "B":
        target = json.loads((PROJECT / "frozen" / "ceiling.json").read_text())["T"]
    jobs = [(ag, arm, i) for i in indices(a.indices) for arm in a.arms.split(",") for ag in a.agents.split(",")]
    log(root, f"START design={a.design} jobs={len(jobs)} workers={a.workers} target={target} spent={backends.spent():.3f}")
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, root, ag, a.design, arm, i, target, a.budget) for ag, arm, i in jobs]
        for f in cf.as_completed(futs):
            f.result()
    log(root, f"END design={a.design} spent={backends.spent():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
