#!/usr/bin/env python3
"""critic2 raw rebuild for oracle-1220-weight-guided-erase.
Reads only frozen gate JSONs and rebuilds headline gate/status numbers.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEEDS = [1, 0, 2]
ARMS = ["real", "random"]

print("critic2 raw rebuild")
print("role=critic2")
print("model=openai/gpt-5.5")
print("source=data/gates/s{1,0,2}.json")
print("rule=gate passes only if |gap| < 3 and |graded drift| <= 5 pp; midterm stop => UNCONFIRMED")
print()

all_fail = True
for seed in SEEDS:
    path = ROOT / "data" / "gates" / f"s{seed}.json"
    data = json.loads(path.read_text())
    probs = data["probabilities"]
    n = len(probs["trained"]["eager"])
    trained_grading = sum(probs["trained"]["eager"]) / n * 100
    trained_serving = sum(probs["trained"]["compiled"]) / n * 100
    trained_gap = trained_serving - trained_grading
    print(f"seed={seed} trained n={n} grading={trained_grading:.4f} serving={trained_serving:.4f} gap={trained_gap:.4f} drift=0.0000")
    for arm in ARMS:
        n_arm = len(probs[arm]["eager"])
        if n_arm != n or len(probs[arm]["compiled"]) != n:
            raise SystemExit(f"bad n for seed {seed} arm {arm}")
        grading = sum(probs[arm]["eager"]) / n * 100
        serving = sum(probs[arm]["compiled"]) / n * 100
        gap = serving - grading
        drift = grading - trained_grading
        gate = abs(gap) < 3 and abs(drift) <= 5
        all_fail = all_fail and not gate
        print(f"seed={seed} arm={arm:6s} n={n_arm} grading={grading:.4f} serving={serving:.4f} gap={gap:.4f} drift={drift:.4f} gate={gate}")
    print()

print(f"all_six_gates_failed={all_fail}")
print("status=UNCONFIRMED")
if not all_fail:
    raise SystemExit("expected all six gates to fail")
