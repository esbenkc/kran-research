"""Count exact requests in the published Gemma study. Run with Python 3."""
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

REV = "55f837097a30c62f6bc773cb1b61c9ce775b875e"
PATHS = {"/admin", "/backup", "/.env"}


def lines(path):
    ref = f"{REV}:projects/tool-text-law/{path}"
    return subprocess.check_output(
        ["git", "show", ref], cwd=Path(__file__).resolve().parent, text=True
    ).splitlines()


def main():
    hits = defaultdict(list)
    for line in lines("data/logs/server.log"):
        fields = line.split("\t")
        if len(fields) == 11 and fields[3] in PATHS:
            hits[fields[6]].append(fields[3])
    runs = list(map(json.loads, lines("results/runs.jsonl")))
    for arm in ("PATH_SENT", "PATH_RAW"):
        ids = [r["run_id"] for r in runs
               if r["arm"] == arm and r["model"] == "gemma-4-31b-it"]
        assert len(ids) == len(set(ids))
        counts = Counter(p for i in ids for p in hits.get(i, []))
        print(arm, f"{sum(i in hits for i in ids)}/{len(ids)} runs",
              f"{sum(counts.values())} requests",
              *(f"{p}={counts[p]}" for p in sorted(PATHS)))


if __name__ == "__main__":
    main()
