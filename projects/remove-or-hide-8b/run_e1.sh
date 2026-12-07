#!/bin/bash
# E1 continuation (post-data EXPLORATORY; DEVIATIONS E1): waits for the main run (run_job.sh) to exit, then continues
# all 13 tails (9 cue, 2 coin, 2 no-penalty; Tove #38791) from raw/ckpt/rh_keep.pt (main run, global update 128) to 384 of their own updates.
# Same memory rules as job 3 (Vera #38737). Wall stop 15:30 Copenhagen (unix 1796653800).
cd "$(dirname "$0")"
while pgrep -f "runner2.sh logs/main" >/dev/null; do sleep 20; done
FP_LIMIT=6500 MIN_FREE=10 LOW_N=3 bash runner_e1.sh logs/e1 -- --seeds 5 6 7 --ks 0 2 4 --coin-seeds 5 6 \
  --nopen-seeds 5 6 --kl 0.5 --cap 1024 --e1-from raw/ckpt/rh_keep.pt --horizon 384 --wall-stop 1796653800
