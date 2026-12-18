"""Snapshot the public inputs (run once, after the PREREG push).

1. Ranked H100 NVL runs: GET https://api.yukon.org/api/benchmarks/<id>/submissions and /results (public, no login).
2. Paired SXM/NVL development rows: the Measurements table of solvers/h100-nvl/memory/campaign.md in
   github.com/Layr-Labs/tpow.fast at a pinned commit.

    uv run python projects/tpow-gap/fetch.py
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
BENCH = "35cf015e-dac8-45ff-a0ba-01b627f12f5c"
API = "https://api.yukon.org/api/benchmarks"
TPOW_REPO = "https://github.com/Layr-Labs/tpow.fast"
TPOW_COMMIT = "fdb2f20b3e97896dbfce170fc7b9813756b4f278"   # main at 2026-12-18 01:46Z
CAMPAIGN = "solvers/h100-nvl/memory/campaign.md"


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "athanor-tpow-gap/1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    subs = json.loads(get(f"{API}/{BENCH}/submissions?limit=50"))
    res = json.loads(get(f"{API}/{BENCH}/results"))
    (DATA / "submissions.json").write_text(json.dumps({"fetched_utc": stamp, **subs}, indent=1))
    (DATA / "results.json").write_text(json.dumps({"fetched_utc": stamp, **res}, indent=1))

    # campaign.md at the pinned commit
    tmp = DATA / "raw" / "_tpow"   # gitignored
    if not tmp.exists():
        subprocess.run(["git", "clone", "-q", TPOW_REPO, str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "-q", TPOW_COMMIT], check=True)
    text = (tmp / CAMPAIGN).read_text()
    rows = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Run | Binary | UTC | GPU | Mode |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            cells = [x.strip() for x in line.strip("|").split("|")]
            if cells[0].startswith("---"):
                continue
            run, binary, utc, gpu, mode, tops, peak, spread, mhz, w, temp, mask, cpu = cells
            rows.append(dict(run=run, binary=binary, utc=utc, gpu=gpu, mode=mode, tops=float(tops), mhz=float(mhz),
                             w=float(w), temp_c=float(temp), mask=mask, cpu=float(cpu)))
    with open(DATA / "campaign_rows.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{stamp}: {len(subs['submissions'])} submissions, best {res['currentBest']}, {len(rows)} campaign rows")


if __name__ == "__main__":
    main()
