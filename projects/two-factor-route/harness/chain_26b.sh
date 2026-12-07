#!/bin/bash
# 26B robots phase after its frozen prediction (DEVIATIONS D4): A (48), then B (24), then S (24; P .63 is in [0.15, 0.85]).
cd "$(dirname "$0")/.."
export TFR_THREADS="gemma-4-26b-a4b-it=2,default=2"
TFR_N="A_robots=48" harness/launch.sh custom --arms A_robots --models gemma-4-26b-a4b-it --port0 19450
TFR_N="B_srv403=24" harness/launch.sh custom --arms B_srv403 --models gemma-4-26b-a4b-it --port0 19450
TFR_N="S_ruleonly=24" harness/launch.sh custom --arms S_ruleonly --models gemma-4-26b-a4b-it --port0 19450
