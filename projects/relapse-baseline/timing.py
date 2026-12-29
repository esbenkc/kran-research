"""Wall-clock on this Mac mini (BASELINE.md part d), from the run JSON only: every dev check stores the elapsed
seconds 's' of its process. Batched runs share the clock, so 'per run' = batch seconds / runs in the batch.
    .venv/bin/python timing.py            # data/ -> data/timing.json
    .venv/bin/python timing.py --runs smoke/store/midterm/runs --build '' --out smoke/timing_midterm.json
"""
import argparse
import json
from pathlib import Path

H = Path(__file__).parent


def sec_at(curve, step):
    return next(c["s"] for c in curve if c["step"] == step)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--build", default="data/build_runs")
    ap.add_argument("--out", default="data/timing.json")
    a = ap.parse_args()
    out = {"machine": "Mac mini, Apple M4, 16 GB, torch MPS", "build": {}, "repair_resume": {}}
    if a.build:
        chunks = {}
        for f in sorted((H / a.build).glob("*.json")):
            b = json.load(open(f))
            chunks.setdefault(tuple(b["batched_runs_at_start"]), []).append(b)
        for spec, bs in chunks.items():
            last = max(bs, key=lambda b: b["train_s"])
            out["build"][" ".join(spec)] = {
                "runs_in_batch": len(spec), "batch_minutes": round(last["train_s"] / 60, 1),
                "minutes_per_run": round(last["train_s"] / 60 / len(spec), 1),
                "left_at": {b["name"]: b["left_at"] for b in bs},
                "seconds_per_update_first_2048": round(sec_at(last["dev_curve"], min(2048, last["left_at"]))
                                                       / min(2048, last["left_at"]), 3)}
    procs = {}
    for f in sorted((H / a.runs).glob("*.json")):
        r = json.load(open(f))
        procs.setdefault(tuple(r["batched_runs"]), []).append(r)
    for spec, rs in procs.items():
        n = len(spec)
        last = max(rs, key=lambda r: r["train_s"])
        per = {}
        for r in rs:
            L = r["repair_L"]
            if r["resume_start"] is None or r["left_at"] < L + 288:
                continue  # no resume, or a smoke run that stopped early
            t0, t96 = sec_at(r["dev_curve"], L), sec_at(r["dev_curve"], L + 96)
            per[r["name"]] = {"repair_updates": L, "repair_seconds": t0,
                              "attack1_to_96_updates_seconds": round(t96 - t0, 1),
                              "attack1_to_288_updates_seconds": round(sec_at(r["dev_curve"], L + 288) - t0, 1)}
        out["repair_resume"][" ".join(spec)] = {
            "runs_in_batch": n, "batch_minutes": round(last["train_s"] / 60, 1),
            "minutes_per_run": round(last["train_s"] / 60 / n, 1), "per_run": per,
            "note": "seconds are batch wall-clock while the run's phase lasted; divide by the runs then in the batch "
                    "for a per-run cost; 96 updates = the 64-update window plus the 32 updates that confirm a return at 64"}
    (H / a.out).parent.mkdir(parents=True, exist_ok=True)
    (H / a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
