#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1
python compact.py
python raw/watchdog.py --cap-gb 4.85 --log data/cache.log -- python recorder.py --backend compile --tag C --split all --n -1 --one-rep --passes rec --builds none,probe --out raw/step2
shasum -a 256 -c raw/cache_sha.txt > data/cache-check.txt
