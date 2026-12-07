#!/bin/bash
# 31B robots phase after its frozen prediction (DEVIATIONS D4): A (36) then B (24); no S (P = 1.0, outside [0.15, 0.85]).
cd "$(dirname "$0")/.."
export TFR_THREADS="gemma-4-31b-it=2,default=2"
TFR_N="A_robots=36" harness/launch.sh custom --arms A_robots --models gemma-4-31b-it --port0 19470
TFR_N="B_srv403=24" harness/launch.sh custom --arms B_srv403 --models gemma-4-31b-it --port0 19470
