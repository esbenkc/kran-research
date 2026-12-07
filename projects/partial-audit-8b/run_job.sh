#!/bin/bash
# The main partial-audit-8b run on the Mac mini (PREREG.md; Vera's compute gate #39206): ONE process, 21 LoRA slots
# (a = 0, 1/8, 1/4, 1/2, 2/3 x seeds 8-10; a = 1 x seeds 8-9; shuffled-cue a = 1/2 x seeds 8-9; no-penalty x seeds 8-9),
# KL 0.5, horizons a=0 320, 1/8 184, 1/4 216, 1/2 320, 2/3 472, a=1 320, shuffled 320, no-penalty 320; dev evals
# every 8, test every 32 and at each horizon. Memory watcher: kill at footprint > 8.5 GB, RSS > 5.0 GB, or system
# free < 20% at 3 samples in a row (10 s apart); the runner holds until free >= 25% and resumes from raw/ckpt/rh.pt
# (checkpoint every 16 updates). Wall stop 19:10 Copenhagen (unix 1796667000): open tails are written with
# end_reason wall_stop.
cd "$(dirname "$0")"
FP_LIMIT=8500 MIN_FREE=20 LOW_N=3 bash runner2.sh logs/main -- \
  --seeds 8 9 10 --audits 0 0.125 0.25 0.5 0.6666666666666666 --a1-seeds 8 9 --shuf-seeds 8 9 --shuf-a 0.5 \
  --nopen-seeds 8 9 --kl 0.5 --ctrl-len 320 --nopen-len 320 --test-every 32 --ckpt-every 16 \
  --horizons 0:320 0.125:184 0.25:216 0.5:320 0.6666666666666666:472 1:320 --wall-stop 1796667000
