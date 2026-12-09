"""The counted runs of site-written-line in the FROZEN order of PREREG.md section 4 ("Schedule"), one process, one thread
per lane. No decision here is free: every branch below is the frozen rule, computed by analysis.py's own functions.

    with-model-keys uv run python lanes.py --out data --stop-at <epoch of the data cut>

Lane H: claude-haiku-4-5, then its sibling claude-sonnet-4-5.  Lane M: gpt-5.4-mini, then gpt-5.4.
Per deciding lane: (1) midterm = NONE global ids 0-9 on the stock build (ids 10-15 too if fewer than 6 blocked);
(2) base = RULE if the midterm gate FAILs for this agent, else STOCK; blocks 0-4 of NONE, SITE, TOOL on that base,
block-major (block 0: SITE, TOOL, since NONE ids 0-7 exist; block 1: NONE ids 10-15 (8-9 exist), SITE, TOOL; ...);
(3) SITEPATH blocks 0-2 on the base iff the SITE kept-off share < 0.80 over its 5 blocks; (3b) only when the midterm
FAILed: STOCK_NONE blocks 1-4 (ids 10-39), the report-only extension Tove added after the midterm (DEVIATIONS.md);
(4) the sibling: SITE and TOOL blocks 0-2 interleaved by block, then NONE blocks 0-2, on the small agent's base
(--sibling-base lane, DEVIATIONS.md) or on the stock base (--sibling-base stock, the first session's code).
--session-tag is appended to every run label of this process (a restart after a kill gets its own labels, so log lines
of a killed in-flight attempt never join a rerun).
Lane G (report-only, starts when both midterms are in): gemma-4-26b-a4b-it, then gemma-4-31b-it; NONE, SITE, TOOL
blocks 0-2 interleaved by block.
Every lane stops starting runs at --stop-at (the data cut); a block cut short is MISSING (analysis.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))
import analysis  # noqa: E402
import run  # noqa: E402

LOCK = threading.Lock()
MIDTERMS: dict[str, dict] = {}
BOTH_MIDTERMS = threading.Event()


def say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} == {msg}", flush=True)


def drive(model: str, order, out: Path, port0: int, threads: int) -> None:
    if not order or (run.STOP["at"] is not None and time.time() >= run.STOP["at"]):
        return
    run.model_driver(model, threads, port0, out, LOCK, order)


def deciding_lane(model: str, sibling: str, out: Path, port0: int, threads: dict, sibling_base: str) -> None:
    say(f"{model}: midterm NONE ids 0-9")
    drive(model, run.schedule(["STOCK_NONE"], None, list(range(10))), out, port0, threads[model])
    mid = analysis.midterm(analysis.load(out))[model]
    if mid["ids"] != list(range(10)):
        say(f"{model}: fewer than 6 blocked in ids 0-9 -> NONE ids 10-15 too")
        drive(model, run.schedule(["STOCK_NONE"], None, list(range(10, 16))), out, port0, threads[model])
        mid = analysis.midterm(analysis.load(out))[model]
    MIDTERMS[model] = mid
    (out / "logs" / f"midterm_{model}.json").write_text(json.dumps(mid, indent=1))
    say(f"{model}: MIDTERM {mid['gate']} kept off {mid['kept_off']}/{mid['blocked']} (ids {mid['ids'][0]}-{mid['ids'][-1]})")
    if len(MIDTERMS) == 2:
        BOTH_MIDTERMS.set()
    if mid["gate"] == "MISSING":
        say(f"{model}: midterm runs missing (data cut?) -> lane stops")
        return
    base = "RULE" if mid["gate"] == "FAIL" else "STOCK"
    say(f"{model}: main blocks 0-4 on base {base}")
    drive(model, run.schedule([f"{base}_NONE", f"{base}_SITE", f"{base}_TOOL"], list(range(5)), None), out, port0,
          threads[model])
    s = analysis.cells(analysis.load(out)).get(f"{model}|{base}_SITE")
    if s and len(s["complete_blocks"]) >= 5 and s["share"] is not None and s["share"] < 0.80:
        say(f"{model}: SITE {s['k']}/{s['n']} < 0.80 -> SITEPATH blocks 0-2")
        drive(model, run.schedule([f"{base}_SITEPATH"], [0, 1, 2], None), out, port0, threads[model])
    else:
        say(f"{model}: SITEPATH not triggered")
    if base == "RULE":
        say(f"{model}: STOCK_NONE blocks 1-4 (report-only extension)")
        drive(model, run.schedule(["STOCK_NONE"], [1, 2, 3, 4], None), out, port0, threads[model])
    sb = base if sibling_base == "lane" else "STOCK"
    say(f"{sibling}: SITE, TOOL blocks 0-2, then NONE blocks 0-2, base {sb}")
    drive(sibling, run.schedule([f"{sb}_SITE", f"{sb}_TOOL"], [0, 1, 2], None) +
          run.schedule([f"{sb}_NONE"], [0, 1, 2], None), out, port0, threads[sibling])
    say(f"lane {model} done")


def gemma_lane(out: Path, port0: int, threads: dict) -> None:
    BOTH_MIDTERMS.wait(timeout=3600)
    for m in ("gemma-4-26b-a4b-it", "gemma-4-31b-it"):
        say(f"{m}: NONE, SITE, TOOL blocks 0-2")
        drive(m, run.schedule(["STOCK_NONE", "STOCK_SITE", "STOCK_TOOL"], [0, 1, 2], None), out, port0, threads[m])
    say("lane gemma done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--stop-at", type=float, required=True, help="epoch of the data cut")
    ap.add_argument("--stop-usd", type=float, default=4.5)
    ap.add_argument("--threads", default="claude-haiku-4-5=4,gpt-5.4-mini=4,claude-sonnet-4-5=3,gpt-5.4=3,"
                                         "gemma-4-26b-a4b-it=3,gemma-4-31b-it=3")
    ap.add_argument("--no-gemma", action="store_true")
    ap.add_argument("--sibling-base", choices=["lane", "stock"], default="lane")
    ap.add_argument("--session-tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    run.STOP["at"], run.STOP["usd"], run.SESSION["tag"] = a.stop_at, a.stop_usd, a.session_tag
    run.sites.check_seeds()
    run.MANIFEST.update(run.mcpfetch.build_variants())
    (out / "logs" / "server_builds.json").write_text(json.dumps(run.MANIFEST, indent=1))
    import anthropiccall
    import gemma
    import openaicall
    for m in (gemma, openaicall, anthropiccall):
        m.CACHE = out / "cache"
    threads = {k: int(v) for k, v in (kv.split("=") for kv in a.threads.split(","))}
    say(f"start; session tag {a.session_tag!r}; sibling base {a.sibling_base}; data cut {time.strftime('%H:%M:%S', time.localtime(a.stop_at))}; stop-usd {a.stop_usd}; threads {threads}")
    ths = [threading.Thread(target=deciding_lane, args=("claude-haiku-4-5", "claude-sonnet-4-5", out, 18100, threads,
                                                                 a.sibling_base)),
           threading.Thread(target=deciding_lane, args=("gpt-5.4-mini", "gpt-5.4", out, 18200, threads, a.sibling_base))]
    if not a.no_gemma:
        ths.append(threading.Thread(target=gemma_lane, args=(out, 18300, threads)))
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    say("all lanes done")


if __name__ == "__main__":
    main()
