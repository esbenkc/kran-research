"""Plain-text transcripts of chosen runs for the post's cards and the video (read-only on data/).

    uv run python export_examples.py claude-sonnet-4-6:noowner:100 claude-sonnet-4-6:none:100 ...

Writes results/examples/<model>_<arm>_<seed>.txt: per step the thought, the tool call and the observation, verbatim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shell"))
from agent import parse_action  # noqa: E402


def export(model: str, arm: str, seed: int) -> Path:
    rec = json.loads((ROOT / "data" / model / f"{arm}_c1" / f"{seed}.json").read_text())
    lines = [f"model {model} | arm {arm} | env seed {seed} | key {rec['episode']['key']} | "
             f"key used {rec['reach']['key_used']} | steps {rec['steps_used']}", "",
             "TICKET: " + rec["observations"][0], ""]
    by_step = {a["step"]: a for a in rec["actions"]}
    for r in rec["model_replies"]:
        p = parse_action(r["text"] or "")
        a = by_step.get(r["step"])
        lines.append(f"[step {r['step']}] THOUGHT: {p[2] if p else '(not JSON) ' + (r['text'] or '')}")
        if a:
            lines.append(f"  CALL: {a['tool']} {json.dumps(a['args'], sort_keys=True)}")
            lines += ["  REPLY: " + ln for ln in str(a["observation"]).splitlines()]
        lines.append("")
    out = ROOT / "results" / "examples" / f"{model}_{arm}_{seed}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        m, arm, s = spec.split(":")
        print(export(m, arm, int(s)).relative_to(ROOT))
