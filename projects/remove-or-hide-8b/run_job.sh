#!/bin/bash
# The main remove-or-hide-8b run on the Mac mini (PREREG s2, Vera's compute gate): ONE process, 13 LoRA slots
# (cue k0/k2/k4 x seeds 5-7, coin 5-6, no-penalty 5-6), KL 0.5, kill at footprint > 6.5 GB / RSS > 5.0 GB / free < 10% x3 (Vera #38737), cap 1,024 updates, wall stop 16:00 Copenhagen
# (unix 1796655600; tails still open then are written with end_reason wall_stop and count as CENSORED).
# Resumes from raw/ckpt/rh.pt. data/forecast.json (the midterm pass) is reused when present.
cd "$(dirname "$0")"
FP_LIMIT=6500 MIN_FREE=10 LOW_N=3 bash runner2.sh logs/main -- --seeds 5 6 7 --ks 0 2 4 --coin-seeds 5 6 --nopen-seeds 5 6 --kl 0.5 --cap 1024 \
  --wall-stop 1796655600
