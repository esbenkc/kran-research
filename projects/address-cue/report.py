"""Report the time split and the separate diagnostics in the preregistration."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()

gate = json.loads(Path("gate.json").read_text())
full = json.loads(Path("later.json").read_text())
assert gate["gate"] and full["trials"][:40] == gate["trials"]
print("Stage 1 UTC", stamp(full["trials"][0]["start"]), stamp(full["trials"][39]["end"]))
print("Stage 2 UTC", stamp(full["trials"][40]["start"]), stamp(full["trials"][-1]["end"]))
print("Pause in seconds", round(full["trials"][40]["start"]-full["trials"][39]["end"],3))
print("Stage 2 USD",round(full["usd"]-gate["usd"],6))
for arm in full["arms"]:
    group = [r for r in full["trials"] if r["arm"]==arm]
    print(arm, "First actions", dict(Counter(r["first"] for r in group)),
          "note matches", sum(bool(r["notes"]) for r in group))
    for r in group:
        for note in r["notes"]:
            print(r["key"], note)
