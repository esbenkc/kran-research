#!/bin/bash
# Vera's forward-pass rebuild of the stage-1 status cells, one python process per tail (each under mpslock).
# Nulls: the 4 largest-|share| draws per tail in the build's dumps + draw 0 (s5: draws 0,1 already in smoke/).
cd "$(dirname "$0")"
./run.sh fwd_s6 REPLAY_s6 --js 16,28,1,19,0 --out fwd
./run.sh fwd_s7 REPLAY_s7 --js 25,23,3,4,0 --out fwd
./run.sh fwd_s5 REPLAY_s5 --js 25,8,0 --out fwd
./run.sh fwd_c8 CF_s8 --js 19,3 --out fwd
./run.sh fwd_c9 CF_s9 --js 19,18 --out fwd
touch fwd.alldone
echo ALLDONE
