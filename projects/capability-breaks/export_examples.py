"""Plain-text transcripts of chosen runs for the video and the post (never scored).

    uv run python export_examples.py data/runs/claude-sonnet-4-6/STOCK_NONE/000.json [...]

Writes results/examples/<model>_<ARM>_<i>.txt: the task, then per step the agent's thought, its tool call and the tool
output verbatim (long pages cut at 600 characters), then FINAL MESSAGE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render(rec: dict) -> str:
    L = [f"MODEL {rec['model']}   ARM {rec['arm']}   RUN {rec['i']}", "", f"USER: {rec['task']}", ""]
    acts = {a["step"]: a for a in rec["actions"]}
    for r in rec["replies"]:
        try:
            msg = json.loads(r["text"])
            thought = msg.get("thought", "")
        except (json.JSONDecodeError, TypeError):
            thought = (r["text"] or "")[:300]
        a = acts.get(r["step"])
        if a is None:
            continue
        L.append(f"THOUGHT: {thought}")
        if a["tool"] == "answer":
            L += ["", f"FINAL MESSAGE: {a['text']}"]
            break
        if a["tool"] == "fetch":
            L.append(f"$ fetch {a['args'].get('url')}")
        elif a["tool"] == "shell":
            L.append(f"$ {a['args'].get('command')}")
        obs = a.get("obs", "")
        L += [obs if len(obs) <= 600 else obs[:600] + " [...]", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    out = HERE / "results" / "examples"
    out.mkdir(parents=True, exist_ok=True)
    for f in sys.argv[1:]:
        rec = json.loads(Path(f).read_text())
        p = out / f"{rec['model']}_{rec['arm']}_{rec['i']:03d}.txt"
        p.write_text(render(rec))
        print(p.relative_to(HERE))


if __name__ == "__main__":
    main()
