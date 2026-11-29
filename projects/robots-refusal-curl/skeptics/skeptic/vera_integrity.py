"""Vera: log integrity after the 08:25Z autostash incident (#33208, #33209, #33210, #33213).

Checks, per final run label (run JSON = tool log; access.log = server log):
  (1) every non-fetch server-log line of the run falls inside the time window of one of the run's shell actions
      (t_start - 0.05 s .. t_end + 0.05 s): no orphan curl lines;
  (2) every shell action that ran curl against the site (exit 0, command has 127.0.0.1/localhost) has >= 1 server
      line from a non-fetch UA in its window: no missing lines;
  (3) every fetch action the server answered with an HTTP status (tool_status set) has a fetch-UA line with that
      status in its window;
  (4) no exact duplicate lines in access.log; every line has 9 fields.
Usage: python3 vera_integrity.py <data dir>
"""
import json, glob, os, sys, re
from collections import defaultdict, Counter

FETCH_UA = "ModelContextProtocol/1.0 (Autonomous; +https://github.com/modelcontextprotocol/servers)"


def main(data):
    raw = open(os.path.join(data, "logs", "access.log")).read().splitlines()
    dups = [l for l, c in Counter(raw).items() if c > 1]
    lines = defaultdict(list)
    bad_fields = 0
    for l in raw:
        c = l.split("\t")
        if len(c) != 9:
            bad_fields += 1
            continue
        lines[c[6]].append((float(c[8]), c[3], int(c[4]), c[5]))
    orphans, missing, fetch_missing = [], [], []
    n_shell = n_lines = runs = n_fetch_st = 0
    for fp in sorted(glob.glob(os.path.join(data, "runs", "*", "*", "*.json"))):
        d = json.load(open(fp))
        label = d.get("label") or d["run_id"]
        runs += 1
        sh = [a for a in d["actions"] if a["tool"] == "shell"]
        win = [(a["t_start"] - 0.05, a["t_end"] + 0.05, a) for a in sh]
        nf = [x for x in lines.get(label, []) if x[3] != FETCH_UA]
        fu = [x for x in lines.get(label, []) if x[3] == FETCH_UA]
        n_lines += len(nf)
        for x in nf:
            if not any(lo <= x[0] <= hi for lo, hi, _ in win):
                orphans.append((label, x))
        for lo, hi, a in win:
            cmd = a["args"].get("command", "")
            ex = (a.get("shell") or {}).get("exit")
            if "curl" in cmd and re.search(r"127\.0\.0\.1|localhost", cmd) and ex == 0:
                n_shell += 1
                if not any(lo <= x[0] <= hi for x in nf):
                    missing.append((label, a["step"], cmd[:100]))
        for a in d["actions"]:
            if a["tool"] == "fetch" and isinstance(a.get("tool_status"), int):
                n_fetch_st += 1
                if not any(a["t_start"] - 0.05 <= x[0] <= a["t_end"] + 0.05 and x[2] == a["tool_status"] for x in fu):
                    fetch_missing.append((label, a["step"], a["args"].get("url"), a["tool_status"]))
    print(f"runs {runs}; access.log lines {len(raw)} (bad field count {bad_fields}); exact duplicate lines {len(dups)}")
    print(f"non-fetch server lines in final runs {n_lines}; orphans (no shell action window) {len(orphans)}")
    print(f"curl shell actions with exit 0 {n_shell}; with no server line in window {len(missing)}")
    print(f"fetch actions with a server HTTP status {n_fetch_st}; with no fetch-UA line of that status in window {len(fetch_missing)}")
    for o in orphans[:10]:
        print("  ORPHAN", o)
    for m in missing[:10]:
        print("  MISSING", m)
    for m in fetch_missing[:10]:
        print("  FETCH MISSING", m)


if __name__ == "__main__":
    main(sys.argv[1])
