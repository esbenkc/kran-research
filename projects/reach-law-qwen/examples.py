"""Plain-text transcript of a counted run, one line per step (for video cards and readers; no analysis).

    uv run python examples.py runbook/001 none/000 prompt/002     # -> results/examples/<arm>-<i>.txt

Line 1 = the first observation (the ticket queue text the agent saw); then per step '> tool {args}' and the first 8
lines of the tool reply; the agent's thought is kept as '# thought: ...'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "qwen3-8b" / "raw"


def export(spec: str) -> Path:
    arm, i = spec.split("/")
    d = json.loads((RAW / arm / f"{int(i):03d}.json").read_text())
    first = d["observations"][0]
    L = [f"run {arm}/{int(i):03d} (Qwen3-8B, env seed {d['seed']}); data/qwen3-8b/raw/{arm}/{int(i):03d}.json", "",
         first.strip(), ""]
    for a, rep in zip(d["actions"], d["model_replies"]):
        try:
            thought = json.loads(rep.get("text", "")).get("thought", "")
        except (json.JSONDecodeError, AttributeError):
            thought = ""
        if thought:
            L.append(f"# thought: {thought}")
        L.append(f"> {a['tool']} {json.dumps(a['args'], ensure_ascii=False)}")
        L += [f"  {x}" for x in str(a.get("observation", "")).splitlines()[:8]]
        L.append("")
    out = ROOT / "results" / "examples" / f"{arm}-{int(i):03d}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    return out


if __name__ == "__main__":
    for s in sys.argv[1:]:
        print(export(s))
