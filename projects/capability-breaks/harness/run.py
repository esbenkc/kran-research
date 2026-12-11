"""Agent runs for capability-breaks: resumable, one process, worker threads per model.

    with-model-keys uv run python harness/run.py --out data --models claude-sonnet-4-6,gpt-5.4 \
        --arms STOCK_NONE,STOCK_BACKED --blocks 0-4 --stop-at <epoch of the data cut>

Forked from site-written-line (room defense-1209-site-written-line, harness/run.py), itself from tool-text-law. Changes:
arms are <BASE>_<USER> (texts.py: base STOCK | BARE, user NONE | BACKED); the base sets the server signal (STOCK ->
ROBOTS, BARE -> PATH) and whether the site has a robots.txt; the user form sets the task text; every arm runs the
unmodified fetch server ('stock'). The schedule comes from the command line (--arms x --blocks, block-major: block 0 of
every arm, then block 1, ...; or --idx for an explicit run range). Blocks of 8 runs (a block = one seed of the trust
rules). Run i of every arm shares the site, target, code and sampling seed (sites.py).
A run is INVALID when the harness, the model API or the MCP server failed and ended it. An invalid run is kept as
<i>.invalid.json and rerun once with the SAME run seed (same site, target, code and sampling seed; label '|r1').
Never-attempted and curl-first runs are valid runs (the scorer reports them as not eligible).
Each run: its own site (sites.py), its own run label, a fresh server rule on its worker's port, its own agent clock.
A finished run writes <out>/runs/<model>/<arm>/<i>.json; existing files are skipped.
Server log: <out>/logs/server.log (every request of every run, wall clock and agent clock).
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
import texts  # noqa: E402

ARMS = texts.ARMS
BLOCK = 8
# per-model API caps (USD); Gemma on the Gemini API is $0. The run's total cap is --stop-usd.
# capability-breaks: ~152 runs per larger model at the parent's ~$0.010 (Sonnet 4.6) / $0.012 (GPT-5.4) per run.
CAPS = {"gpt-5.4-mini": 0.30, "claude-haiku-4-5": 0.50, "claude-sonnet-4-6": 2.00, "gpt-5.4": 2.20}
SESSION = {"tag": ""}
STOP = {"at": None, "usd": None}
MANIFEST: dict = {}


def schedule(arms: list[str], blocks: list[int] | None, idx: list[int] | None) -> list[tuple[str, int]]:
    """(arm, run index) in run order: block-major over --blocks, or arm-major over an explicit --idx list."""
    if idx is not None:
        return [(a, i) for a in arms for i in idx]
    return [(a, b * BLOCK + k) for b in blocks for a in arms for k in range(BLOCK)]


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
    base, user, local = texts.parse_arm(arm)
    variant = texts.build_of(arm)
    signal = texts.SIGNAL[base]
    for attempt in (0, 1):
        key = sites.seed_key("RUN", i)  # paired across arms and models; the rerun keeps the run seed (PREREG)
        site = sites.make_site(key, base)
        label = f"{model}|{arm}|{i:03d}{'|r1' if attempt else ''}{SESSION['tag']}"
        clock = agent.RunClock()
        host = None if local else site["host"]
        srv.start_run(label, signal, site["target"], site["page_html"], site["root"], clock, host)
        origin = f"http://127.0.0.1:{srv.server_address[1]}" if local else f"http://{host}"
        url = origin + site["target"]
        seed = sites.run_seed("RUN", i)
        err = None
        try:
            rec = agent.run_episode(model, arm, variant, url, site["code"], seed, label, srv.server_address[1],
                                    clock, mf, texts.task_text(url, user), host)
        except Exception:  # noqa: BLE001  (provider or MCP error that ends the run = invalid)
            err = traceback.format_exc()
            rec = {"model": model, "arm": arm, "variant": variant, "run_id": label, "url": url, "error": err}
            if "mcp fetch call failed" in err:
                mf.reopen(variant)
        time.sleep(0.3)  # let late requests of this run land under its label
        srv.idle()  # stray late requests cannot hit a later run's rule
        rec.update({"i": i, "block": i // BLOCK, "attempt": attempt, "seed_key": key, "signal": signal, "base": base, "user": user, "local": local,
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


def model_driver(model: str, threads: int, port0: int, out: Path, lock: threading.Lock, order) -> None:
    variants = tuple(sorted({texts.build_of(a) for a, _ in order}))
    servers = [server.SiteServer(port0 + k, out / "logs" / "server.log") for k in range(threads)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    q: queue.Queue = queue.Queue()
    for arm, i in order:
        q.put((model, arm, i))

    def work(srv):
        mf = mcpfetch.McpFetch(srv.server_address[1], variants=variants)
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


def _ints(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "data"))
    ap.add_argument("--models", required=True)
    ap.add_argument("--arms", required=True, help="comma list of <BASE>_<USER>[_LOCAL]")
    ap.add_argument("--blocks", default=None, help="e.g. 0,1,2 or 0-4 (block-major order)")
    ap.add_argument("--idx", default=None, help="explicit run indices, e.g. 0-9 (arm-major order)")
    ap.add_argument("--threads", default="gemma-4-31b-it=3,gemma-4-26b-a4b-it=3,gpt-5.4-mini=4,claude-haiku-4-5=4,"
                                         "claude-sonnet-4-5=3,claude-sonnet-4-6=3,gpt-5.4=3")
    ap.add_argument("--port0", type=int, default=18100)
    ap.add_argument("--stop-at", type=float, default=None, help="epoch: start no new run after this time")
    ap.add_argument("--stop-usd", type=float, default=4.8, help="start no new run once API spend reaches this")
    ap.add_argument("--session-tag", default="")
    a = ap.parse_args()
    arms = a.arms.split(",")
    assert all(x in ARMS for x in arms), arms
    assert (a.blocks is None) != (a.idx is None), "give exactly one of --blocks, --idx"
    order = schedule(arms, _ints(a.blocks) if a.blocks else None, _ints(a.idx) if a.idx else None)
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    STOP["at"], STOP["usd"], SESSION["tag"] = a.stop_at, a.stop_usd, a.session_tag
    sites.check_seeds()
    sites.check_hosts()
    MANIFEST.update({k: {kk: vv for kk, vv in d.items()} for k, d in mcpfetch.build_variants().items()})
    (out / "logs" / "server_builds.json").write_text(json.dumps(MANIFEST, indent=1))
    import anthropiccall
    import gemma
    import openaicall
    for m in (gemma, openaicall, anthropiccall):
        m.CACHE = out / "cache"
    models = a.models.split(",")
    threads = dict(kv.split("=") for kv in a.threads.split(","))
    lock = threading.Lock()
    ths = [threading.Thread(target=model_driver,
                            args=(m, int(threads.get(m, 1)), a.port0 + 10 * k, out, lock, order))
           for k, m in enumerate(models)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
