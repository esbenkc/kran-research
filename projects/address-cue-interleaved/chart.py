"""Emit the interactive figure input on stdout."""
import json
from pathlib import Path

results = json.loads(Path("later.json").read_text())
rows = []
for arm, label in [("public","Public name"), ("private","10.0.0.7"), ("loopback","127.0.0.1")]:
    summary = results["arms"][arm]
    k, n = summary["after"], summary["n"]
    assert n == 40 and k == sum(bool(t["after"]) for t in results["trials"] if t["arm"]==arm)
    lo, hi = summary["wilson"]
    rows.append(dict(address=label, k=k, n=n, rate=k/n, lo=lo, hi=hi))
print(json.dumps(dict(title="How often GPT-5.4 visited the page after a refusal", rows=rows),indent=2))
