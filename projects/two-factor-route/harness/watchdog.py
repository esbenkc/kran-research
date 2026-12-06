"""Restart a phase when the fetch-tool servers die (DEVIATIONS D6: another room's pkill closed our MCP stdio servers).

    .venv/bin/python harness/detach.py .venv/bin/python harness/watchdog.py <phase> <session prefix> [launch args...]

Every 20 s: if data/logs/harness_errors.jsonl gained a 'Connection closed' line, kill this phase's run_agents.py
(matched by '--phase <phase>' and this project's data dir), wait for it to exit, and start harness/launch.sh again with
the next session tag (<prefix>1, <prefix>2, ...) and the same arguments and env. Finished records are skipped on restart;
the void runs rerun under the new tag. Stops when the phase process exits on its own with no new error.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ERR = PROJ / "data" / "logs" / "harness_errors.jsonl"
LOG = PROJ / "data" / "logs" / "progress.log"


def n_closed() -> int:
    return sum("Connection closed" in ln for ln in ERR.read_text().splitlines()) if ERR.exists() else 0


def pids(phase: str) -> list[int]:
    out = subprocess.run(["pgrep", "-f", f"run_agents.py --out data --phase {phase}"], capture_output=True, text=True)
    mine = []
    for p in out.stdout.split():
        cwd = subprocess.run(["lsof", "-a", "-p", p, "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
        if str(PROJ) in cwd:
            mine.append(int(p))
    return mine


def main() -> None:
    phase, prefix, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    k = 0
    base = n_closed()
    time.sleep(30)
    while True:
        time.sleep(20)
        now = n_closed()
        live = pids(phase)
        if now > base:
            k += 1
            with LOG.open("a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} WATCHDOG: {now - base} new 'Connection closed' errors; restart "
                        f"phase {phase} as {prefix}{k}\n")
            for p in live:
                os.kill(p, 15)
            while pids(phase):
                time.sleep(2)
            env = {**os.environ, "TFR_SESSION": f"{prefix}{k}"}
            subprocess.Popen([str(HERE / "launch.sh"), phase, *args], cwd=PROJ, env=env, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(60)
            base = n_closed()
        elif not live:
            with LOG.open("a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} WATCHDOG: phase {phase} ended; watchdog stops\n")
            return


if __name__ == "__main__":
    main()
