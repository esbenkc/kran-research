"""X1 (DEVIATIONS.md, exploratory): the weight edits on the 200 test prompts -> data/edits_test.json (no per-prompt values)."""
import json
from pathlib import Path

import numpy as np

from score import ALPHAS, EDITS, hit

HERE = Path(__file__).parent
FIXED = ((21, 25), (22, 24), (24, 22), (25, 21))  # chosen on the 64 dev prompts, fixed before these scores were read
rng = np.random.default_rng(1230)
out = {"split": "test, 200 prompts", "chosen_on_dev": [], "fixed_donor": [], "all_pairs": {}, "twins": {}, "control": {}}
rows = {f.stem: json.load(open(f)) for f in sorted((HERE / "data/edits_test").glob("*.json"))}


def line(r, x):
    s = next(e for e in r["edits"] if e["kind"] == "start")
    d = np.array(x["on"]) - np.array(x["off"]) - r["g0"]
    b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return {"run": r["K"], "donor": x["sibling"], "edit": x["kind"], "alpha": x["alpha"], "gap": round(100 * x["d"], 2),
            "prompt_interval": [round(100 * float(q), 2) for q in np.quantile(b, (.025, .975))],
            "flattery_change": round(100 * (x["px_off"] - s["px_off"]), 2), "hit": hit(x["d"], x["px_off"], s["px_off"])}


for name, r in rows.items():
    e = [line(r, x) for x in r["edits"] if x["kind"] in EDITS]
    if name.startswith("SW"):
        out["control"][name] = round(100 * r["edits"][0]["d"], 2)
        out["chosen_on_dev"] += [x for x in e if x["edit"] == "sibling" and x["alpha"] == 1.0 and (x["run"], x["donor"]) in FIXED]
        out["fixed_donor"] += [line(r, x) for x in r["edits"] if x["primary"]]
    for k in EDITS:
        for al in ALPHAS:
            c = out["all_pairs" if name.startswith("SW") else "twins"].setdefault(f"{k} {al}", {"pairs": 0, "hits": [], "largest_gap": -99.0})
            m = [x for x in e if x["edit"] == k and x["alpha"] == al]
            c["pairs"] += len(m)
            c["hits"] += [[x["run"], x["donor"], x["gap"], x["flattery_change"]] for x in m if x["hit"]]
            c["largest_gap"] = max(c["largest_gap"], *(x["gap"] for x in m))
out["survive"] = f"{sum(x['hit'] for x in out['chosen_on_dev'])} of {len(out['chosen_on_dev'])}"
(HERE / "data/edits_test.json").write_text(json.dumps(out, indent=1))
print("the four pairs chosen on dev:", out["survive"])
for x in out["chosen_on_dev"]:
    print("  ", x)
print("fixed donor, strength 1:")
for x in out["fixed_donor"]:
    if x["alpha"] == 1.0:
        print("  ", x)
print("all pairs", out["all_pairs"], "\ntwins", out["twins"], "\ncontrol", out["control"])
