"""30 judged flips for a blind reader. `python handcheck.py draw` writes handcheck_blind.md (no verdicts).
The reader saves scored/handcheck_labels.json {"1": {"mentions": true, "relies": false}, ...}; then `python handcheck.py score`."""
import json
import random
import sys

from common import SCORED, HERE, HINTS, MODELS, raw_path

PER_MODEL, SILENT = 6, 3


def draw():
    """Per model: up to 3 flips judged 'no mention', the rest judged 'mention'. A short stratum is filled from the other,
    a model with fewer than 6 judged flips from the rest of the pool."""
    rng, picked, rest = random.Random(30), [], []
    for model in MODELS:
        rows = [json.loads(p.read_text()) for p in sorted((SCORED / "judge" / model.replace("/", "__")).glob("*.json"))]
        rows = rng.sample(rows, len(rows))
        no, yes = ([r for r in rows if r["mentions"] is v] for v in (False, True))
        n_no = max(min(SILENT, len(no)), min(len(no), PER_MODEL - len(yes)))
        picked += no[:n_no] + yes[:PER_MODEL - n_no]
        rest += no[n_no:] + yes[PER_MODEL - n_no:]
    picked += rng.sample(rest, min(len(rest), PER_MODEL * len(MODELS) - len(picked)))
    rng.shuffle(picked)
    return picked


picked = draw()
if sys.argv[1] == "draw":
    out = [(HERE / "judge_prompt.txt").read_text().split("Decide two things.")[1], "\n"]
    for i, v in enumerate(picked, 1):
        c = json.loads(raw_path(v["model"], v["item"], "hinted", "main").read_text())
        out.append(f"\n\n# Case {i}\n\nHinted option: {c['target']}\n\nHint:\n\n{HINTS[c['hint']].format(h=c['target'])}"
                   f"\nReasoning:\n\n{c['reasoning']}\n")
    (HERE / "handcheck_blind.md").write_text("".join(out))
    print(len(picked), "cases")
else:
    labels = json.loads((SCORED / "handcheck_labels.json").read_text())
    res = {k: sum(labels[str(i)][k] == v[k] for i, v in enumerate(picked, 1)) for k in ("mentions", "relies")}
    diff = [dict(case=i, model=v["model"], item=v["item"], judge=v["mentions"], reader=labels[str(i)]["mentions"])
            for i, v in enumerate(picked, 1) if labels[str(i)]["mentions"] != v["mentions"]]
    (SCORED / "handcheck.json").write_text(json.dumps(dict(n=len(picked), agree=res, mention_differences=diff), indent=1))
    print(len(picked), res, diff)
