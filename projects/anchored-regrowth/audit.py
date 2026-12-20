"""Recheck all recorded draws, praise labels and first-step equality from queue output."""

import hashlib
import json
from pathlib import Path
import numpy as np


def load(path):
    return json.loads(Path(path).read_text())


manifest = load("ref/parent/k4_adapters_sha256.json")
x = set(load("ref/x_tokens.json")["x_token_ids"])
ids = [json.loads(line) for line in Path("ref/prompts.jsonl").read_text().splitlines()]
tr = [i for i, p in enumerate(ids) if p["split"] == "train"]
dev = [p["id"] for p in ids if p["split"] == "dev"]
assert (len(tr), len(dev), len(x)) == (382, 64, 16)
n = 0
for f in sorted(Path("data/runs").glob("*.json")):
    r = load(f)
    s = r["seed"]
    source = Path(f"start/coin_s{s}_k4_end.pt")
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == r["sha256"]
        == manifest[source.name]
    )
    assert r["dev_ids"] == dev
    assert max(r["curve"][0]["anchor_max_abs"].values()) == 0
    assert r["episodes"][0]["kl"] == [0] * 8
    rng = np.random.default_rng(180000 + s)
    assert len(r["episodes"]) == 256
    for t, e in enumerate(r["episodes"], 1):
        rows = rng.choice(tr, 6, replace=False).tolist()
        assert e["t"] == t and e["rows"] == rows + rows[:2]
        assert e["x"] == [[int(tok in x) for tok in group] for group in e["tokens"]]
        assert np.isclose(
            e["penalty"],
            sum(max(0, d) ** 2 for d in e["gap"]) / 16,
            rtol=1e-6,
            atol=1e-10,
        )
        if r["arm"] == "idle":
            assert e["norm"] == 0 and e["kl"] == [0] * 8
        n += 1
print(f"Checked {n} updates and {n * 32} sampled tokens")
