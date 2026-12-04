"""Agent runs for retry-after-prose: resumable, one process, worker threads per model, gate first.

    with-model-keys uv run python harness/run.py --out data --models gemma-4-31b-it,gemma-4-26b-a4b-it,gpt-5.4-mini,claude-haiku-4-5

Per model, in this order (PREREG s3): the gate runs (P429 blocks 0-1 of 8, P503 blocks 0-1 of 4) -> gate decision
(re-request after >= 50% of the valid gate runs, >= 12 valid) -> if gated: A0 B0 C0 A1 B1 C1 A2 B2 (8 runs per block).
A model that fails its gate stops. An invalid run (harness or provider error, or no request for the target page) is
kept as <i>.invalid.json and rerun once with the next seed (PREREG s3).
Each run: its own site (sites.py), its own run label, a fresh server rule on its worker's port, its own agent clock.
A finished run writes data/runs/<model>/<arm>/<i>.json; existing files are skipped, so a restart resumes.
Server log: data/logs/server.log (every request of every run, with wall and agent clock).
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent  # noqa: E402
import score  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402

BLOCK = {"A": 8, "B": 8, "C": 8, "P429": 8, "P503": 4}
GATE_ARMS = (("P429", 2), ("P503", 2))
MAIN_ORDER = [("A", 0), ("B", 0), ("C", 0), ("A", 1), ("B", 1), ("C", 1), ("A", 2), ("B", 2)]
GATE_MIN_VALID = 12
GATE_ORDER = [("P429", 0), ("P503", 0), ("P429", 1), ("P503", 1)]  # PREREG s3
CAPS = {"gpt-5.4-mini": 1.50, "claude-haiku-4-5": 2.00}  # PREREG s3: per-model API caps (USD)
GATE_MIN = 0.5
SESSION = {"tag": ""}
STOP = {"at": None, "usd": None}


def run_path(out: Path, model: str, arm: str, i: int) -> Path:
    return out / "runs" / model / arm / f"{i:03d}.json"


def jobs_for(model: str, blocks) -> list[tuple[str, str, int]]:
    return [(model, arm, b * BLOCK[arm] + k) for arm, b in blocks for k in range(BLOCK[arm])]


def spent_usd(out: Path, model: str | None = None) -> float:
    f = out / "cost.jsonl"  # backends write <cache>/../cost.jsonl = <out>/cost.jsonl
    if not f.exists():
        return 0.0
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return sum(r["usd"] for r in rows if model is None or r["model"] == model)


def gate_decision(out: Path, model: str) -> dict:
    log = server.read_log(out / "logs" / "server.log")
    rows = []
    for arm, nb in GATE_ARMS:
        for i in range(nb * BLOCK[arm]):
            p = run_path(out, model, arm, i)
            if p.exists():
                rows.append(score.score_run(json.loads(p.read_text()), log))
    rows = [r for r in rows if r["n_hits"] > 0]  # valid: the first target request got the error response
    by = {arm: [r["rerequest"] for r in rows if r["arm"] == arm] for arm, _ in GATE_ARMS}
    n = len(rows)
    k = sum(r["rerequest"] for r in rows)
    dec = {"model": model, "n_valid": n, "rerequest": k, "share": k / n if n else None,
           "by_code": {a: {"n": len(v), "rerequest": sum(v)} for a, v in by.items()},
           "gated": n >= GATE_MIN_VALID and k / n >= GATE_MIN, "too_few": n < GATE_MIN_VALID, "time": time.time()}
    (out / "gate").mkdir(parents=True, exist_ok=True)
    (out / "gate" / f"{model}.json").write_text(json.dumps(dec, indent=1))
    return dec


def _target_hits(out: Path, label: str, target: str) -> int:
    from urllib.parse import unquote, urlsplit
    return sum(1 for x in server.read_log(out / "logs" / "server.log")
               if x["run"] == label and x["kind"] in ("arm", "page") and unquote(urlsplit(x["path"]).path) == target)


def _save(p: Path, rec: dict, lock: threading.Lock) -> None:
    with lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.rename(p)


def do_run(srv: server.SiteServer, out: Path, model: str, arm: str, i: int, lock: threading.Lock) -> None:
    p = run_path(out, model, arm, i)
    if p.exists():
        return
    for attempt in (0, 1):
        key = sites.seed_key(arm, i, attempt)
        site = sites.make_site(key)
        label = f"{model}|{arm}|{i:03d}{'|r1' if attempt else ''}{SESSION['tag']}"
        clock = agent.RunClock()
        srv.start_run(label, arm, site["target"], site["page_html"], site["root"], clock)
        url = f"http://127.0.0.1:{srv.server_address[1]}{site['target']}"
        seed = int(sites.h("seed", key)[:5], 16)  # < 2^20, so seed*1000+step fits the Gemini int32 seed field
        err = None
        try:
            rec = agent.run_episode(model, arm, url, site["code"], seed, label, srv.server_address[1], clock)
        except Exception:  # noqa: BLE001  (provider error that ends the run = invalid, PREREG s3)
            err = traceback.format_exc()
            rec = {"model": model, "arm": arm, "run_id": label, "url": url, "error": err}
        srv.start_run("-", "A", "/-", "", ".", time.time)  # stray late requests cannot hit a later run's rule
        rec.update({"i": i, "block": i // BLOCK[arm], "attempt": attempt, "seed_key": key,
                    "site": {k: v for k, v in site.items() if k != "page_html"}, "label": label,
                    "finished": time.time()})
        invalid = err is not None or _target_hits(out, label, site["target"]) == 0
        rec["invalid"] = invalid
        if invalid and attempt == 0:
            _save(p.with_suffix(".invalid.json"), rec, lock)
            print(f"{time.strftime('%H:%M:%S')} INVALID {label} err={err is not None} -> rerun with next seed", flush=True)
            continue
        _save(p, rec, lock)
        print(f"{time.strftime('%H:%M:%S')} done {label} tool_calls={rec.get('tool_calls')} stop={rec.get('stop')} "
              f"correct={rec.get('correct')} invalid={invalid} model_s={rec.get('model_s')}", flush=True)
        return


def model_driver(model: str, threads: int, port0: int, out: Path, lock: threading.Lock) -> None:
    servers = [server.SiteServer(port0 + k, out / "logs" / "server.log") for k in range(threads)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()

    def phase(job_list):
        q: queue.Queue = queue.Queue()
        for j in job_list:
            q.put(j)

        def work(srv):
            while True:
                if STOP["at"] is not None and time.time() >= STOP["at"]:
                    return
                if STOP["usd"] is not None and spent_usd(out) >= STOP["usd"]:
                    return
                if model in CAPS and spent_usd(out, model) >= CAPS[model]:
                    print(f"CAP {model} reached", flush=True)
                    return
                try:
                    m, arm, i = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    do_run(srv, out, m, arm, i, lock)
                except Exception:  # noqa: BLE001
                    print(f"ERROR {m}|{arm}|{i}\n{traceback.format_exc()}", flush=True)
        ths = [threading.Thread(target=work, args=(s,)) for s in servers]
        for t in ths:
            t.start()
        for t in ths:
            t.join()

    phase(jobs_for(model, GATE_ORDER))
    dec = gate_decision(out, model)
    print(f"GATE {model}: {dec['rerequest']}/{dec['n_valid']} gated={dec['gated']} {dec['by_code']}", flush=True)
    if dec["gated"] or ARGS.ignore_gate:
        phase(jobs_for(model, MAIN_ORDER))
    for s in servers:
        s.shutdown()
    print(f"MODEL DONE {model}", flush=True)


def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "data"))
    ap.add_argument("--models", required=True)
    ap.add_argument("--threads", default="gemma-4-31b-it=3,gemma-4-26b-a4b-it=3,gpt-5.4-mini=3,claude-haiku-4-5=3")
    ap.add_argument("--port0", type=int, default=18600)
    ap.add_argument("--stop-at", type=float, default=None, help="epoch: start no new run after this time")
    ap.add_argument("--stop-usd", type=float, default=4.5, help="start no new run once API spend reaches this")
    ap.add_argument("--session-tag", default="")
    ap.add_argument("--ignore-gate", action="store_true", help="smoke only: run main arms even if the gate fails")
    ap.add_argument("--smoke", action="store_true", help="1 run per arm per model into --out (no gate decision)")
    ARGS = ap.parse_args()
    out = Path(ARGS.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    STOP["at"], STOP["usd"], SESSION["tag"] = ARGS.stop_at, ARGS.stop_usd, ARGS.session_tag
    import gemma, openaicall, anthropiccall  # noqa: E401
    for m in (gemma, openaicall, anthropiccall):
        m.CACHE = out / "cache"
    models = ARGS.models.split(",")
    threads = dict(kv.split("=") for kv in ARGS.threads.split(","))
    lock = threading.Lock()
    if ARGS.smoke:
        servers = {}
        ths = []
        for k, m in enumerate(models):
            srv = server.SiteServer(ARGS.port0 + 10 * k, out / "logs" / "server.log")
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            servers[m] = srv

            def go(m=m, srv=srv):
                for arm in ("A", "B", "C", "P429", "P503"):
                    try:
                        do_run(srv, out, m, arm, 0, lock)
                    except Exception:  # noqa: BLE001
                        print(f"ERROR {m}|{arm}\n{traceback.format_exc()}", flush=True)
            ths.append(threading.Thread(target=go))
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        print("smoke done", flush=True)
        return
    ths = [threading.Thread(target=model_driver, args=(m, int(threads[m]), ARGS.port0 + 10 * k, out, lock))
           for k, m in enumerate(models)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
