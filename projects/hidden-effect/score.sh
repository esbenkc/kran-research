#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1
for i in 0 1 2; do
    ps -axo rss,comm | sort -nr | head -5
    python raw/watchdog.py --cap-gb 4.85 --log data/s$i.log -- python measure.py "$i"
done
ps -axo rss,comm | sort -nr | head -5
python report.py
