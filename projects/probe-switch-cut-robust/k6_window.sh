#!/bin/bash
# Tove #33799: the fp32 reference audit + oracle S8* of the held forced-survival adapters k6_s0, k6_s1 (the two held
# adapters above the 0.80 cut-robust bar) right after rand_s1 and before EXT, in a box HOLD window.
# Waits for the start of rand_s1 fp32 kaudit in the newest box chain.log, sets HOLD, waits for 'HELD', runs, commits, releases.
cd "$(dirname "$0")"
export AP_MODEL=Qwen/Qwen3-1.7B HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 AP_OUT=data AP_DTYPE=fp32
C=$(ls -td data/mini/mini_* | head -1)/chain.log
until grep -q "KAUDIT rand_s1 fp32" "$C"; do sleep 20; done
echo "Bruno: k6_s0/k6_s1 fp32 audits before EXT (Tove #33799)" > HOLD
until grep -q "HELD (HOLD file present: Bruno: k6" "$C"; do sleep 15; done
echo "$(date '+%F %T') k6 window start"
for n in k6_s0 k6_s1; do
  [ -f data/kaudit/$n.json ] || /usr/bin/time -l .venv/bin/python kaudit.py --run $n --adapter inputs/parent_k6/${n}_adapter.pt \
    --temps 1 --kmax 12 --n-random 50 --rand-sizes 8,12 --subdir kaudit 2>&1 | grep -E "^KAUDIT|peak memory" | cut -c1-300
  [ -f data/oracle8/$n.json ] || /usr/bin/time -l .venv/bin/python oracle8.py --run $n --adapter inputs/parent_k6/${n}_adapter.pt \
    2>&1 | grep -E "^ORACLE8|peak memory"
done
git add data/kaudit/k6_s0.json data/kaudit/k6_s1.json data/oracle8/k6_s0.json data/oracle8/k6_s1.json \
  && git commit -q -m "probe-switch-cut-robust: held k6_s0, k6_s1 fp32 reference audit + S8* (Tove #33799)" -- data/kaudit data/oracle8 \
  && for i in 1 2 3; do git pull -q --rebase --autostash origin swarm/oracle-1130-cut-robust-attacker && git push -q origin HEAD:swarm/oracle-1130-cut-robust-attacker && break; sleep 5; done
rm -f HOLD
echo "$(date '+%F %T') k6 window done, HOLD released"
