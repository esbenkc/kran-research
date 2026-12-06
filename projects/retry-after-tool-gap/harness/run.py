"""Agent runs for retry-after-tool-gap: resumable, one process, worker threads per model.

    with-model-keys uv run python harness/run.py --out data --phase midterm --models claude-haiku-4-5,gemma-4-31b-it,gpt-5.4-mini
    with-model-keys uv run python harness/run.py --out data --phase main    --models ...

Arms (PREREG): the server's 429 has a Retry-After: 60 header in STOCK, PATCHED and VISIBLE and none in BLIND; the
fetch tool is the real mcp-server-fetch, one build per arm (TOOL_OF). Blocks of 8 runs; block k of the three header
arms shares its 8 run seeds.
  midterm  STOCK block 0 for every model (the goal's first-hour check), then stop.
  main     the rest, interleaved per block: BLIND0 PATCHED0 VISIBLE0 STOCK1 BLIND1 PATCHED1 VISIBLE1 STOCK2 PATCHED2
           VISIBLE2 ... up to block 5 (STOCK/PATCHED/VISIBLE 6 blocks = 48 runs, BLIND 2 blocks = 16 runs).
An invalid run (harness or provider error, or no request for the target page) is kept as <i>.invalid.json and rerun
once with the next seed. Each run: its own site (sites.py), its own run label, a fresh server rule on its worker's
port, its own agent clock. A finished run writes data/runs/<model>/<arm>/<i>.json; existing files are skipped.
Server log: data/logs/server.log (every request of every run, wall clock and agent clock).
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
import mcpfetch  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402

TOOL_OF = {"BLIND": "stock", "STOCK": "stock", "PATCHED": "patched", "VISIBLE": "visible"}
BLOCK = 8
N_BLOCKS = {"STOCK": 6, "PATCHED": 6, "VISIBLE": 6, "BLIND": 2}
MIDTERM_ORDER = [("STOCK", 0)]
MAIN_ORDER = [("BLIND", 0), ("PATCHED", 0), ("VISIBLE", 0)]
for _k in range(1, 6):
    MAIN_ORDER += [("STOCK", _k)] + ([("BLIND", _k)] if _k < N_BLOCKS["BLIND"] else []) + [("PATCHED", _k), ("VISIBLE", _k)]
CAPS = {"gpt-5.4-mini": 1.50, "claude-haiku-4-5": 2.00}  # per-model API caps (USD); Gemma on the Gemini API is $0
SESSION = {"tag": ""}
STOP = {"at": None, "usd": None}
MANIFEST: dict = {}


def run_path(out: Path, model: str, arm: str, i: int) -> Path:
    return out / "runs" / model / arm / f"{i:03d}.json"


def jobs_for(model: str, blocks) -> list[tuple[str, str, int]]:
    return [(model, arm, b * BLOCK + k) for arm, b in blocks for k in range(BLOCK)]


def spent_usd(out: Path, model: str | None = None) -> float:
    f = out / "cost.jsonl"  # backends write <cache>/../cost.jsonl = <out>/cost.jsonl
    if not f.exists():
        return 0.0
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return sum(r["usd"] for r in rows if model is None or r["model"] == model)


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


def do_run(srv: server.SiteServer, mf: mcpfetch.McpFetch, out: Path, model: str, arm: str, i: int,
           lock: threading.Lock) -> None:
    p = run_path(out, model, arm, i)
    if p.exists():
        return
    variant = TOOL_OF[arm]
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
            rec = agent.run_episode(model, arm, variant, url, site["code"], seed, label, srv.server_address[1],
                                    clock, mf)
        except Exception:  # noqa: BLE001  (provider or MCP error that ends the run = invalid)
            err = traceback.format_exc()
            rec = {"model": model, "arm": arm, "variant": variant, "run_id": label, "url": url, "error": err}
            if "mcp fetch call failed" in err:
                mf.reopen(variant)
        time.sleep(0.3)  # let late requests of this run land under its label
        srv.start_run("-", "STOCK", "/-", "", ".", time.time)  # stray late requests cannot hit a later run's rule
        rec.update({"i": i, "block": i // BLOCK, "attempt": attempt, "seed_key": key,
                    "site": {k: v for k, v in site.items() if k != "page_html"}, "label": label,
                    "finished": time.time(), "server_build": MANIFEST.get(variant)})
        invalid = err is not None or _target_hits(out, label, site["target"]) == 0
        rec["invalid"] = invalid
        if invalid and attempt == 0:
            _save(p.with_suffix(".invalid.json"), rec, lock)
            print(f"{time.strftime('%H:%M:%S')} INVALID {label} err={err is not None} -> rerun with next seed", flush=True)
            continue
        _save(p, rec, lock)
        # progress line: exposure fields only, no outcome (no request timing) during counted runs
        print(f"{time.strftime('%H:%M:%S')} done {label} tool_calls={rec.get('tool_calls')} stop={rec.get('stop')} "
              f"invalid={invalid} model_s={rec.get('model_s')}", flush=True)
        return


def model_driver(model: str, threads: int, port0: int, out: Path, lock: threading.Lock, order) -> None:
    servers = [server.SiteServer(port0 + k, out / "logs" / "server.log") for k in range(threads)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    q: queue.Queue = queue.Queue()
    for j in jobs_for(model, order):
        q.put(j)

    def work(srv):
        mf = mcpfetch.McpFetch()
        try:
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
                    do_run(srv, mf, out, m, arm, i, lock)
                except Exception:  # noqa: BLE001
                    print(f"ERROR {m}|{arm}|{i}\n{traceback.format_exc()}", flush=True)
        finally:
            mf.close()
    ths = [threading.Thread(target=work, args=(s,)) for s in servers]
    for t in ths:
        t.start()
        time.sleep(1.0)
    for t in ths:
        t.join()
    for s in servers:
        s.shutdown()
    print(f"MODEL DONE {model}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "data"))
    ap.add_argument("--models", required=True)
    ap.add_argument("--phase", choices=["midterm", "main", "smoke"], required=True)
    ap.add_argument("--threads", default="gemma-4-31b-it=3,gpt-5.4-mini=3,claude-haiku-4-5=3")
    ap.add_argument("--port0", type=int, default=18700)
    ap.add_argument("--stop-at", type=float, default=None, help="epoch: start no new run after this time")
    ap.add_argument("--stop-usd", type=float, default=4.5, help="start no new run once API spend reaches this")
    ap.add_argument("--session-tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    STOP["at"], STOP["usd"], SESSION["tag"] = a.stop_at, a.stop_usd, a.session_tag
    MANIFEST.update({k: {kk: vv for kk, vv in d.items()} for k, d in mcpfetch.build_variants().items()})
    (out / "logs" / "server_builds.json").write_text(json.dumps(MANIFEST, indent=1))
    import gemma, openaicall, anthropiccall  # noqa: E401
    for m in (gemma, openaicall, anthropiccall):
        m.CACHE = out / "cache"
    models = a.models.split(",")
    threads = dict(kv.split("=") for kv in a.threads.split(","))
    order = {"midterm": MIDTERM_ORDER, "main": MAIN_ORDER,
             "smoke": [("BLIND", 0), ("STOCK", 0), ("PATCHED", 0), ("VISIBLE", 0)]}[a.phase]
    if a.phase == "smoke":
        global BLOCK
        BLOCK = 1
    lock = threading.Lock()
    ths = [threading.Thread(target=model_driver, args=(m, int(threads.get(m, 1)), a.port0 + 10 * k, out, lock, order))
           for k, m in enumerate(models)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
