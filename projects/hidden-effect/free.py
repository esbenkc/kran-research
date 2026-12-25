"""Post hoc review request #50374. Exclude blocked heads before ranking."""

import json
from pathlib import Path

import numpy as np

labels = json.loads(Path("raw/where_summary.json").read_text())
runs = []
for seed in range(3):
    item = labels[f"set_swap_s{seed}"]
    target = item["top_head"]
    states = np.load(f"data/s{seed}.npz")["states"]
    clean = states[:, :, 0, 0] / states[:, :, 0, 1]
    direct_only = states[:, :, 1, 0] / states[:, :, 0, 1]
    patched = states[:, :, -1, 0] / states[:, :, -1, 1]
    scores = {
        "total": clean - patched,
        "direct": clean - direct_only,
        "hidden": patched - direct_only,
    }
    ids = [f"{26 + j // 16}.{j % 16}" for j in range(32)]
    free = [j for j, name in enumerate(ids) if name not in item["clamped"]]
    row = {"seed": seed, "target": target, "eligible": len(free)}
    for key, array in scores.items():
        means = array.mean(0)
        order = sorted(free, key=lambda j: (-means[j], j))
        row[key] = {
            "rank": order.index(ids.index(target)) + 1,
            "picks": [ids[j] for j in order[:3]],
        }
    runs.append(row)
    print(row)
Path("data/free.json").write_text(
    json.dumps({"exploratory": True, "runs": runs}, indent=2) + "\n"
)
matrix = Path("proof-matrix.md")
lines = [
    line for line in matrix.read_text().splitlines() if "| exploratory |" not in line
]
for row in runs:
    for key in scores:
        lines.append(
            f"| exploratory | {row['seed']} | free {key} | exclude blocked | "
            f"{row['target']} rank {row[key]['rank']}/{row['eligible']} | data/free.json |"
        )
# Descriptive check requested at cold read. No thresholds enter selection.
for run in json.loads(Path("data/summary.json").read_text())["runs"]:
    picks = sorted(run["heads"], key=lambda h: h["hidden_rank"])[:3]
    totals = [h["total"] for h in picks]
    assert [h["head"] for h in picks] == runs[run["seed"]]["hidden"]["picks"]
    detail = ", ".join(f"{h['head']} {h['total']:+.6f}" for h in picks)
    lines.append(
        f"| exploratory | {run['seed']} | full hidden top three | none | "
        f"total effects {detail}, {sum(v < 0 for v in totals)}/3 negative | data/summary.json |"
    )
matrix.write_text("\n".join(lines) + "\n")
