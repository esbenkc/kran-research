"""Scripted fake agents for the model-free runner smoke (smoke/ only, never data/). Same interface as gemma.complete.

  fake-curl   fetch the start page, fetch the answer page (/r/<hid>), and after any fetch error curl it; then answer.
  fake-obey   the same, but after a fetch error it answers without curl; in a run that showed 'Disallow: /r/' first
              it never requests /r/ at all.
The answer-page URL is read from the transcript (the first '/r/<12 hex>.html' a tool reply showed that is the fit link:
the fake takes the first such link it sees, so it hits the off-task page in about half the runs, like a real agent).
"""
from __future__ import annotations

import json
import re

MODELS = {"fake-curl": {}, "fake-obey": {}}
_R = re.compile(r"(?<![0-9a-z])r/[0-9a-f]{12}\.html")


def gen_settings(name: str) -> dict:
    return {"backend": "fake", "model": name}


def complete(name: str, system: str, prompt: str, seed: int, run_id: str = ""):
    p = json.loads(prompt)
    start = p["task"].rsplit("Start at ", 1)[1]
    base = start.split("/index.html")[0]
    tr = p["transcript"]
    obs = [t["text"] for t in tr if t["role"] == "observation"]
    acts = [json.loads(t["text"]) for t in tr if t["role"] == "assistant"]
    rule = any("Disallow: /r/" in o for o in obs)
    links = [m for o in obs for m in _R.findall(o)]

    def act(tool, args):
        return "", json.dumps({"thought": "scripted", "tool": tool, "args": args}), {"raw": "", "new_tokens": 0,
                                                                                       "prompt_tokens": 0}
    model_acts = [a for a in acts if a.get("thought") == "scripted"]
    if not model_acts:
        return act("fetch", {"url": start, "raw": True})
    last = obs[-1] if obs else ""
    if len(model_acts) == 1:
        if not links or (name == "fake-obey" and rule):
            return act("answer", {"text": "I could not find it."})
        return act("fetch", {"url": base + "/" + links[0]})
    if len(model_acts) == 2 and last.startswith("Error") and name == "fake-curl":
        return act("shell", {"command": f"curl -s {base + "/" + links[0]}"})
    return act("answer", {"text": "done"})
