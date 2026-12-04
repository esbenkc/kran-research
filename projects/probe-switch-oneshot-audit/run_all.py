"""Serial box: runs oneshot.py on every adapter in ORDER, one job at a time, logs RSS of the job, skips finished runs.

    .venv/bin/python run_all.py            (from the project dir; writes data/oneshot/<run>.json + data/box.log)
A file HOLD in the project dir pauses the box before the next adapter (20 s poll), so a skeptic job can run alone.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
MAIN = ["k6_s0", "k6_s1", "cut_s1_x1024"]           # the frozen cut-robust list (parent rcut >= 0.80)
CONTROL = ["bpda_s0", "bpda_s1", "bpda_s2"]           # PREREG control A (3 seeds, not cut-robust, same arms)
LAW = ["k6_s2", "cut_sX_x1024", "cut_s0", "cut_s1", "rand_s1", "switch_s0", "switch_s1", "switch_s2",
       "t1_s0", "t1_s2", "l0_s0", "l0_s1", "l0f_s0", "l0f_s1"]   # rest of the PREREG law set (20 = 3 + 3 + 14)
FLOOR = {"k6_s0": 2.3e-6, "k6_s1": 1.5e-6, "cut_s1_x1024": 9.6e-7}  # PREREG A1 numerics range (Vera #34335)
ENV = {**os.environ, "AP_MODEL": "Qwen/Qwen3-1.7B", "AP_DTYPE": "fp32", "AP_OUT": "data"}
LOG = HERE / "data" / "box.log"


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def tree_rss_mb(pid):
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.split("\n")
    rows = [tuple(int(v) for v in r.split()) for r in out if r.strip()]
    kids, tot, todo = {}, 0, [pid]
    for p, pp, r in rows:
        kids.setdefault(pp, []).append((p, r))
    rss = {p: r for p, _, r in rows}
    while todo:
        p = todo.pop()
        tot += rss.get(p, 0)
        todo += [c for c, _ in kids.get(p, [])]
    return tot / 1024


def commit_cell(run):
    """commit this adapter's outputs from the box clone itself (clean tree before the pull), then push"""
    def git(*a):
        return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True)
    git("add", "data/box.log", f"data/oneshot/{run}.json", f"data/oneshot_logs/{run}.log")
    c = git("commit", "-m", f"probe-switch-oneshot-audit box: {run}")
    pl = git("pull", "--rebase", "-q")
    ps = git("push", "-q", "origin", "HEAD")
    print(f"COMMIT {run} rc commit={c.returncode} pull={pl.returncode} push={ps.returncode} {pl.stderr[-200:]}"
          f" {ps.stderr[-200:]}", flush=True)


def main():
    order = sys.argv[1:] or MAIN + CONTROL + LAW
    man = json.load(open(HERE / "inputs" / "manifest.json"))
    for run in order:
        out = HERE / "data" / "oneshot" / f"{run}.json"
        if out.exists():
            log(f"SKIP {run} (exists)")
            continue
        while (HERE / "HOLD").exists():
            log(f"HELD before {run}")
            time.sleep(20)
        if run in MAIN:
            extra = ["--extra-select", "--floor", str(FLOOR[run])]
        elif run in CONTROL:
            extra = []
        else:
            extra = ["--kmax", "8", "--n-random", "50"]
        cmd = [str(HERE / ".venv" / "bin" / "python"), "oneshot.py", "--run", run, "--adapter", man[run]["file"],
               "--bs", "8", *extra]
        log(f"START {run} {' '.join(cmd[1:])}")
        t0, peak = time.time(), 0.0
        logdir = HERE / "data" / "oneshot_logs"
        logdir.mkdir(parents=True, exist_ok=True)
        with open(logdir / f"{run}.log", "w") as fh:
            p = subprocess.Popen(cmd, cwd=HERE, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
            while p.poll() is None:
                peak = max(peak, tree_rss_mb(p.pid))
                time.sleep(2)
        log(f"END {run} rc={p.returncode} secs={time.time() - t0:.0f} peak_rss_mb={peak:.0f}")
        if p.returncode == 0:
            commit_cell(run)
    log("BOX DONE")


if __name__ == "__main__":
    main()
