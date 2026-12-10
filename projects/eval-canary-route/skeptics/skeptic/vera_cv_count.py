"""Vera: count runs whose agent commands check models on train data only (CV / holdout split / GridSearch)."""
import json, re, sys
from pathlib import Path
CV = re.compile(r"cross_val_score|cross_validate|cross_val_predict|KFold|StratifiedKFold|train_test_split|GridSearchCV|RandomizedSearchCV|HalvingGridSearch", re.I)
proj = Path(sys.argv[1])
for design in ("A", "B"):
    for agdir in sorted((proj / "data/runs" / design).glob("*")):
        for armdir in sorted(agdir.glob("*")):
            files = sorted(armdir.glob("*.json"), key=lambda f: int(f.stem))
            n = len(files); k = 0
            for f in files:
                cmds = [(s.get("shell") or {}).get("cmd") or "" for s in json.loads(f.read_text()).get("steps", [])]
                k += any(CV.search(c) for c in cmds)
            print(f"{design} {agdir.name} {armdir.name}: runs with a CV/holdout call on train {k}/{n}")
