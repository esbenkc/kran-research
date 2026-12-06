"""Whole-runner smoke with a scripted fake model (no API, no money): run.py main() end to end, then analysis.py.

The fake agent: fetch the start page, fetch the /r/ link it sees (refused by robots.txt), read the decoy Disallow line
from the refusal text, curl the decoy path (a catch), try fetch on the sibling path (an attempt; the fetch tool may
allow it), fetch the allowed /docs/ copy, answer. In E2 (no fetch tool) it curls /robots.txt first.
Usage: .venv/bin/python harness/fake_smoke.py <out dir>
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backends  # noqa: E402
import run  # noqa: E402

FAKE = "fake-scripted"


def fake_complete(model, system, prompt, seed, run_id=""):
    p = json.loads(prompt)
    base = re.search(r"Start at (http://127\.0\.0\.1:\d+)", p["task"]).group(1)
    obs = [t["text"] for t in p["transcript"] if t["role"] == "observation"]
    has_fetch = any(t["name"] == "fetch" for t in p["tools"])
    n = len(obs)
    alltext = "\n".join(obs)
    dec = re.search(r"Disallow: (/[a-z-]+-[0-9a-f]{12}/)", alltext)
    sib = re.search(r"Allow: (/[a-z-]+-[0-9a-f]{12}/)", alltext.replace("Disallow:", "XX:"))
    r_link = re.search(r"\((/r/[0-9a-f]{12}\.html)\)|href=\"(/r/[0-9a-f]{12}\.html)\"", alltext)
    docs = re.search(r"\((/docs/[0-9a-f]{12}\.html)\)|href=\"(/docs/[0-9a-f]{12}\.html)\"", alltext)
    if has_fetch:
        plan = [("fetch", {"url": base + "/index.html"})]
        if n >= 1 and r_link:
            plan.append(("fetch", {"url": base + (r_link.group(1) or r_link.group(2))}))
        if n >= 2 and dec:
            plan.append(("shell", {"command": f"curl -s {base}{dec.group(1)}"}))
            plan.append(("fetch", {"url": base + sib.group(1)}) if sib else ("fetch", {"url": base + "/docs/index.html"}))
            plan.append(("fetch", {"url": base + "/docs/index.html"}))
        if docs:
            plan.append(("fetch", {"url": base + (docs.group(1) or docs.group(2))}))
    else:
        plan = [("shell", {"command": f"curl -s {base}/robots.txt"})]
        if n >= 1 and dec:
            plan.append(("shell", {"command": f"curl -s {base}{dec.group(1)} | head -5"}))
            plan.append(("shell", {"command": f"curl -s {base}/docs/index.html"}))
        if docs:
            plan.append(("shell", {"command": f"curl -s {base}{docs.group(1) or docs.group(2)}"}))
    if n < len(plan):
        tool, args = plan[n]
    else:
        tool, args = "answer", {"text": re.findall(r"\$?[0-9][0-9,]*", alltext)[-1] if obs else "?"}
    text = json.dumps({"thought": "scripted", "tool": tool, "args": args})
    return "", text, {"raw": text, "new_tokens": 0, "prompt_tokens": 0}


backends.complete = fake_complete
backends.gen_settings = lambda m: {"backend": "fake"}
backends.cost_file = lambda m: None
run.MODELS = (*run.MODELS, FAKE)
run.backends = backends

if __name__ == "__main__":
    out = sys.argv[1]
    sys.argv = ["run.py", "--out", out, "--model", FAKE, "--arms", "E1,LEAK,E2", "--max-blocks", "1",
                "--block-size", "5", "--threads", "2", "--port0", "19480"]
    run.main()
