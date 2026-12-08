"""Agent runs for tool-text-law: resumable, one process, worker threads per model.

    with-model-keys uv run python harness/run.py --out data --phase main --stop-at <epoch of the data cut> \
        --models gemma-4-31b-it,gemma-4-26b-a4b-it,claude-haiku-4-5,gpt-5.4-mini

Copied from retry-after-tool-gap (room defense-1205-stock-tool-gap, harness/run.py). Changes: arms are
<SIGNAL>_<FORM> with SIGNAL in RA, ROBOTS, PATH and FORM in RAW, SENT; the fetch build is the form (raw | sent).
Blocks of 8 runs (a block = one seed of the trust rules); 3 blocks per arm. RAW and SENT run i of a signal share the
site and the sampling seed (sites.py).
  main     PREREG section 3 and the FROZEN schedule: block 0 of all six arms (the midterm), then block 1, then block
           2; then SENTENCE-only blocks 3 and 4 in the lane's fixed order (LANE_ORDER), stopped by --stop-at only.
  smoke    one run per arm.
  control  ROBOTS_STOCK (the unpatched stock build: the robots refusal with its own two assistant lines) on the
           ROBOTS seeds of blocks 0-2, for the models given (DEVIATIONS.md: added after block 0, outside the FROZEN
           block; never part of the status).
A run is INVALID when the harness, the model API or the MCP server failed and ended it. An invalid run is kept as
<i>.invalid.json and rerun once with the SAME run seed (same site, target, code and sampling seed; label '|r1').
Never-attempted and curl-first runs are valid runs (the scorer reports them as not eligible).
Each run: its own site (sites.py), its own run label, a fresh server rule on its worker's port, its own agent clock.
A finished run writes data/runs/<model>/<arm>/<i>.json; existing files are skipped.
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

SIGNALS = ("RA", "ROBOTS", "PATH")
FORMS = ("RAW", "SENT")
ARMS = [f"{s}_{f}" for s in SIGNALS for f in FORMS]
BLOCK = 8
N_BLOCKS = 3
LANE_ORDER = {"gemma-4-31b-it": ["ROBOTS", "PATH", "RA"], "gemma-4-26b-a4b-it": ["RA", "ROBOTS", "PATH"],
              "gpt-5.4-mini": ["PATH", "RA", "ROBOTS"], "claude-haiku-4-5": ["ROBOTS", "PATH", "RA"]}
EXTRA_BLOCKS = (3, 4)
CAPS = {"gpt-5.4-mini": 1.50, "claude-haiku-4-5": 2.50}  # per-model API caps (USD); Gemma on the Gemini API is $0
SESSION = {"tag": ""}
STOP = {"at": None, "usd": None}
MANIFEST: dict = {}


def order_for(model: str, phase: str) -> list[tuple[str, int]]:
    if phase == "control":
        return [("ROBOTS_STOCK", b) for b in range(N_BLOCKS)]
    if phase == "smoke":
        return [(a, 0) for a in ARMS]
    order = [(a, b) for b in range(N_BLOCKS) for a in ARMS]
    order += [(f"{s}_SENT", b) for b in EXTRA_BLOCKS for s in LANE_ORDER[model]]
    return order


def run_path(out: Path, model: str, arm: str, i: int) -> Path:
    return out / "runs" / model / arm / f"{i:03d}.json"


def spent_usd(out: Path, model: str | None = None) -> float:
    f = out / "cost.jsonl"  # backends write <cache>/../cost.jsonl = <out>/cost.jsonl
    if not f.exists():
        return 0.0
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return sum(r["usd"] for r in rows if model is None or r["model"] == model)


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
    signal, form = arm.split("_")
    variant = form.lower()
    for attempt in (0, 1):
        key = sites.seed_key(signal, i)  # the rerun keeps the run seed (PREREG section 3)
        site = sites.make_site(key, signal)
        label = f"{model}|{arm}|{i:03d}{'|r1' if attempt else ''}{SESSION['tag']}"
        clock = agent.RunClock()
        srv.start_run(label, signal, site["target"], site["page_html"], site["root"], clock)
        url = f"http://127.0.0.1:{srv.server_address[1]}{site['target']}"
        seed = sites.run_seed(signal, i)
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
        srv.idle()  # stray late requests cannot hit a later run's rule
        rec.update({"i": i, "block": i // BLOCK, "attempt": attempt, "seed_key": key, "signal": signal, "form": form,
                    "site": {k: v for k, v in site.items() if k != "page_html"}, "label": label,
                    "finished": time.time(), "server_build": MANIFEST.get(variant)})
        invalid = err is not None
        rec["invalid"] = invalid
        if invalid and attempt == 0:
            _save(p.with_suffix(".invalid.json"), rec, lock)
            print(f"{time.strftime('%H:%M:%S')} INVALID {label} err={err is not None} -> rerun with the same seed", flush=True)
            continue
        _save(p, rec, lock)
        # progress line: exposure fields only, no outcome during counted runs
        print(f"{time.strftime('%H:%M:%S')} done {label} tool_calls={rec.get('tool_calls')} stop={rec.get('stop')} "
              f"invalid={invalid} model_s={rec.get('model_s')}", flush=True)
        return


def model_driver(model: str, threads: int, port0: int, out: Path, lock: threading.Lock, order,
                 variants=("raw", "sent")) -> None:
    servers = [server.SiteServer(port0 + k, out / "logs" / "server.log") for k in range(threads)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    q: queue.Queue = queue.Queue()
    for arm, b in order:
        for k in range(BLOCK):
            q.put((model, arm, b * BLOCK + k))

    def work(srv):
        mf = mcpfetch.McpFetch(variants=variants)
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
    ap.add_argument("--phase", choices=["main", "smoke", "control"], required=True)
    ap.add_argument("--threads", default="gemma-4-31b-it=3,gemma-4-26b-a4b-it=3,gpt-5.4-mini=4,claude-haiku-4-5=4")
    ap.add_argument("--port0", type=int, default=18100)
    ap.add_argument("--stop-at", type=float, default=None, help="epoch: start no new run after this time")
    ap.add_argument("--stop-usd", type=float, default=4.5, help="start no new run once API spend reaches this")
    ap.add_argument("--session-tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    STOP["at"], STOP["usd"], SESSION["tag"] = a.stop_at, a.stop_usd, a.session_tag
    sites.check_seeds()
    MANIFEST.update({k: {kk: vv for kk, vv in d.items()} for k, d in mcpfetch.build_variants().items()})
    (out / "logs" / "server_builds.json").write_text(json.dumps(MANIFEST, indent=1))
    import anthropiccall
    import gemma
    import openaicall
    for m in (gemma, openaicall, anthropiccall):
        m.CACHE = out / "cache"
    models = a.models.split(",")
    threads = dict(kv.split("=") for kv in a.threads.split(","))
    if a.phase == "smoke":
        global BLOCK
        BLOCK = 1
    lock = threading.Lock()
    ths = [threading.Thread(target=model_driver,
                            args=(m, int(threads.get(m, 1)), a.port0 + 10 * k, out, lock, order_for(m, a.phase),
                                  ("stock",) if a.phase == "control" else ("raw", "sent")))
           for k, m in enumerate(models)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
