#!/bin/bash
# J2 blind replication (DEVIATIONS D4, report-only): list-free-trigger REPLAY_s5-7 (switch) + CF_s8/9 (no switch,
# yoked 8<-5, 9<-6), fresh streams 3_218_000+K / 4_218_000+K, stop-rule repair, resume to 1,472. Starts after J1 ends.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
while kill -0 60908 2>/dev/null; do sleep 10; done
mkdir -p logs data/j2
exec .venv/bin/python rr_next.py --runs RREP:5:1472 RREP:6:1472 RREP:7:1472 RCF:8:1472 RCF:9:1472 --yoke 8:5,9:6 \
  --stream-base 3218000 --gen-base 4218000 --adapters raw/adapters_in --raw raw/j2 --out data/j2/runs \
  --wall-stop 2026-12-18T05:15 "$@"
