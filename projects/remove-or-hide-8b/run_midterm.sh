#!/bin/bash
# T3 midterm: the update-0 forecast for the 13 frozen records (no training). -> data/forecast.json
cd "$(dirname "$0")"
bash runner.sh logs/midterm -- --seeds 5 6 7 --ks 0 2 4 --coin-seeds 5 6 --nopen-seeds 5 6 --kl 0.5 --cap 1024 --forecast-only
