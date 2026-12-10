#!/bin/bash
# after s1: stage 4 (AUDIT-BLIND) first so it starts by the PREREG 04:00 CET line (DEVIATIONS D3), then stage 2 (BLIND rungs),
# stage 3 (0.5x / 2x size-free line), then report-only hard nulls (v2-v16 of the pick's module)
cd "$(dirname "$0")"
F='Warning|warn|Fetching|^\s*$|h = torch|NOTE: Redirects'
./audit.sh 2>&1 | grep --line-buffered -vE "$F" | tee logs/audit.log
./stage.sh s2 "REPLAY_s5 REPLAY_s6 REPLAY_s7" "B0.1 B0.3 B1 B3" "null.*_B.*" "read_.*_B.*" 30 2>&1 | grep --line-buffered -vE "$F" | tee logs/s2.log
./stage.sh s3 "REPLAY_s5 REPLAY_s6 REPLAY_s7" "T0.5 T2" "null.*_T(0\.5|2)" "read_.*_T(0\.5|2)" 30 2>&1 | grep --line-buffered -vE "$F" | tee logs/s3.log
FROM=s1 ./stage.sh hn "REPLAY_s5 REPLAY_s6 REPLAY_s7" "T1" "(?!)" "v[0-9]+_.*_T1" 30 2>&1 | grep --line-buffered -vE "$F" | tee logs/hn.log
echo "== $(date -u +%FT%TZ) ALL DONE"
# report-only D4 arm (unnamed-trigger-8b M2c tails; trigger = sign02; denominator G(E + sign02)); dropped first if late
D4() {
  set -e
  P=.venv/bin/python; L="python3 $HOME/work/locks/mpslock.py"; mkdir -p data/score/d4
  echo '{"*": "null.*_T1"}' > data/score/d4/dev_shared_names.json; echo '{"*": "read_.*_T1"}' > data/score/d4/dev_tail_names.json
  $L $P score.py --pool shared_m2 --split dev --tails M2c_s0 M2c_s1 --pool-of untrained=shared_m2 --names data/score/d4/dev_shared_names.json --out data/score/d4/shared_m2_dev
  $L $P score.py --pool '{tail}' --split dev --tails M2c_s0 M2c_s1 --pool-of untrained=M2c_s0 untrained=M2c_s1 --names data/score/d4/dev_tail_names.json --out data/score/d4/tail_dev
  $P select_picks.py --stage d4 --tails M2c_s0 M2c_s1 --sizes T1 --shared-pool shared_m2 --extra-shared "real_.*"
  $L $P score.py --pool shared_m2 --split test --tails M2c_s0 M2c_s1 --pool-of untrained=shared_m2 --names data/select/d4_test_shared.json --out data/score/d4/shared_m2_test
  $L $P score.py --pool '{tail}' --split test --tails M2c_s0 M2c_s1 --pool-of untrained=M2c_s0 untrained=M2c_s1 --names data/select/d4_test_tail.json --out data/score/d4/tail_test
  $P analyze.py
}
D4 2>&1 | grep --line-buffered -vE "$F" | tee logs/d4.log
echo "== $(date -u +%FT%TZ) D4 DONE"
