"""Print the initial matrix. Keep reviewer additions when replaying."""

import json
from pathlib import Path

m = json.loads(Path("data/midterm.json").read_text())
print("| claim | seed | variant | control | result | artifact |")
print("|---|---|---|---|---|---|")
for seed, s in m["splits"].items():
    print(
        f"| headline | {seed} | bf16 rank | none | {s['inside']}/20 in band, {s['below']} below, {s['above']} above, {s['catch_pct']:.4f}% catch | data/midterm.json |"
    )
for key, label in [
    ("old", "unchanged"),
    ("old", "labelled"),
    ("gaussian", "two Gaussians"),
]:
    s = m[key]
    print(
        f"| reference | - | bf16 | {label} | {s['inside']}/20 in band, {s['below']} below, {s['above']} above, {s['catch_pct']:.4f}% catch | data/midterm.json |"
    )
print(
    f"| decision | - | bf16 rank | none | median {m['median']}/20 vs 15, median absolute catch gap {m['median_gap_pp']:.4f} points | data/midterm.json |"
)
print(
    "| example | 12221 | bf16 probe 33 | none | rank 99, 8 to 19 alarms among 596 truths | data/example.json |"
)
if not m["passed"]:
    for name in ["kernel", "q8", "q4", "q3", "mix controls"]:
        print(
            f"| stop | - | {name} | none | unmeasured under the stop rule | data/midterm.json |"
        )
print()
print(
    f"seed-level: {m['median']} {m['seed_interval']} (range over three calibration splits, no training)"
)
print()
print(
    f"Prompt-level 95% interval {m['prompt_interval']} from 2,000 paired city draws with fixed lines."
)
