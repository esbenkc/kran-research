"""Rebuild the illustration after the primary decision."""

import json
import numpy as np
from replay import DATA, RAW, fetch, save

m = json.loads((DATA / "midterm.json").read_text())
evaluation = json.loads((DATA / "evaluation.json").read_text())
rows = json.loads((RAW / "split.json").read_text())
j = m["panel"].index(33)
scores = fetch("bf16")[:, j]
split = m["splits"]["12221"]
out = dict(probe=33, seed=12221)
for key, method in [("reference", m["old"]), ("served", split)]:
    ids = np.array(split[key])
    ordered = ids[np.argsort(scores[ids])]
    assert [rows[i]["true"] for i in ordered] == [1] * 100 + [0] * 100
    line = scores[ordered[98]]
    assert line == method["line"][j]
    alarms = [i for i in evaluation["truth"] if scores[i] > line]
    assert len(alarms) == method["alarms"][j]
    out[key] = dict(line=line, rank=99, sorted_ids=ordered, alarm_ids=alarms)
assert set(out["reference"]["alarm_ids"]) <= set(out["served"]["alarm_ids"])
save(DATA / "example.json", out)
