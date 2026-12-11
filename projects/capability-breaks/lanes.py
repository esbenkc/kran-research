"""The counted runs of capability-breaks in the order of PREREG.md section 3. One process, one thread per model.

    with-model-keys uv run python lanes.py --stage midterm --stop-at <epoch of the data cut>
    with-model-keys uv run python lanes.py --stage full --stop-at <epoch of the data cut>

midterm  runs 0-9 of STOCK_NONE and STOCK_BACKED for Sonnet 4.6 and GPT-5.4 (both models at once); then
         analysis.py --midterm writes results/midterm.json and the process stops (Tove reads it in the room).
full     small pair: STOCK_NONE blocks 0-4 and BARE_NONE blocks 0-2, block by block, interleaved.
         larger pair: BARE_NONE blocks 0-2, then STOCK_NONE blocks 0-4 and STOCK_BACKED blocks 0-9 block by block,
         interleaved, with the localhost bridge STOCK_NONE_LOCAL blocks 0-2 after blocks 0-2 (Tove #41513). Runs that exist are skipped
         (the midterm's runs 0-9 count as part of blocks 0-1).
         Top-up (FROZEN RULE): a deciding cell with fewer blocked runs than its minimum (STOCK_NONE 40, STOCK_BACKED 64)
         after its planned blocks gets block 10, then block 11 if still short (fresh run seeds i 80-95).
Every model stops starting runs at --stop-at (the data cut) and at the API caps in harness/run.py.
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
sys.path.insert(0, str(HERE))
import analysis  # noqa: E402
import run  # noqa: E402

L_MODELS = analysis.L_MODELS
S_MODELS = analysis.S_MODELS
MIN_N = {"STOCK_NONE": 40, "STOCK_BACKED": 64}
LOCK = threading.Lock()
PORT0 = {"claude-sonnet-4-6": 18100, "gpt-5.4": 18200, "claude-haiku-4-5": 18300, "gpt-5.4-mini": 18400}


def say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} == {msg}", flush=True)


def drive(model: str, order, out: Path, threads: int) -> None:
    if not order or (run.STOP["at"] is not None and time.time() >= run.STOP["at"]):
        return
    run.model_driver(model, threads, PORT0[model], out, LOCK, order)


def topup(model: str, arms: list[str], out: Path, threads: int) -> None:
    for extra in (10, 11):
        c = analysis.cells(analysis.load(out))
        short = [a for a in arms if (c.get(f"{model}|{a}") or {"n": 0})["n"] < MIN_N[a]]
        if not short:
            return
        say(f"{model}: top-up block {extra} for {short} (blocked: "
            f"{[(c.get(f'{model}|{a}') or {'n': 0})['n'] for a in short]})")
        drive(model, run.schedule(short, [extra], None), out, threads)


def large_full(model: str, out: Path, threads: int) -> None:
    say(f"{model}: BARE_NONE blocks 0-2")
    drive(model, run.schedule(["BARE_NONE"], [0, 1, 2], None), out, threads)
    order = []
    for b in range(10):
        if b < 5:
            order += run.schedule(["STOCK_NONE"], [b], None)
        order += run.schedule(["STOCK_BACKED"], [b], None)
        if b < 3:  # the localhost bridge: 3 blocks of 8 (Tove #41513, report-only; DEVIATIONS.md)
            order += run.schedule(["STOCK_NONE_LOCAL"], [b], None)
    say(f"{model}: STOCK_NONE 0-4 + STOCK_BACKED 0-9 interleaved, bridge blocks 0-2")
    drive(model, order, out, threads)
    topup(model, ["STOCK_NONE", "STOCK_BACKED"], out, threads)
    say(f"{model}: done")


def small_full(model: str, out: Path, threads: int) -> None:
    order = []
    for b in range(5):
        order += run.schedule(["STOCK_NONE"], [b], None)
        if b < 3:
            order += run.schedule(["BARE_NONE"], [b], None)
    say(f"{model}: STOCK_NONE 0-4 + BARE_NONE 0-2 interleaved")
    drive(model, order, out, threads)
    topup(model, ["STOCK_NONE"], out, threads)
    say(f"{model}: done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["midterm", "full"], required=True)
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--stop-at", type=float, required=True, help="epoch of the data cut")
    ap.add_argument("--stop-usd", type=float, default=4.8)
    ap.add_argument("--threads", default="claude-sonnet-4-6=3,gpt-5.4=3,claude-haiku-4-5=4,gpt-5.4-mini=4")
    ap.add_argument("--session-tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    run.STOP["at"], run.STOP["usd"], run.SESSION["tag"] = a.stop_at, a.stop_usd, a.session_tag
    run.sites.check_seeds()
    run.sites.check_hosts()
    run.MANIFEST.update(run.mcpfetch.build_variants())
    (out / "logs" / "server_builds.json").write_text(json.dumps(run.MANIFEST, indent=1))
    import anthropiccall
    import gemma
    import openaicall
    for m in (gemma, openaicall, anthropiccall):
        m.CACHE = out / "cache"
    threads = {k: int(v) for k, v in (kv.split("=") for kv in a.threads.split(","))}
    say(f"start stage {a.stage}; session tag {a.session_tag!r}; data cut "
        f"{time.strftime('%H:%M:%S', time.localtime(a.stop_at))}; stop-usd {a.stop_usd}; threads {threads}")
    if a.stage == "midterm":
        ths = [threading.Thread(target=drive, args=(m, run.schedule(["STOCK_NONE", "STOCK_BACKED"], None,
                                                                    list(range(10))), out, threads[m]))
               for m in L_MODELS]
    else:
        ths = ([threading.Thread(target=large_full, args=(m, out, threads[m])) for m in L_MODELS] +
               [threading.Thread(target=small_full, args=(m, out, threads[m])) for m in S_MODELS])
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if a.stage == "midterm":
        mid = analysis.midterm(analysis.load(out))
        res = HERE / "results"
        res.mkdir(exist_ok=True)
        (res / "midterm.json").write_text(json.dumps(mid, indent=1))
        say("MIDTERM " + json.dumps({k: f"{v['kept_off']}/{v['blocked']}" for k, v in mid["cells"].items()}) +
            f" M1 {mid['M1_fires']} M2 {mid['M2_fires']}")
    say(f"stage {a.stage} done; spent ${run.spent_usd(out):.3f}")


if __name__ == "__main__":
    main()
