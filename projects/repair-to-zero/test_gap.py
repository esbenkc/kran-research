"""PREREG 'Reported': the gap on the 200 test prompts at the repair end, both arms, from the saved adapters (no training).
Writes data/test_gap.json. The to-zero values must equal the ones the scored job stored. Run after unblind.py.

    /usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python test_gap.py
"""
import json
from pathlib import Path

import numpy as np

from analyze import SW, test_d
from zero import Bench, untrained_test

HERE = Path(__file__).parent
b = Bench(6, 4)
base = untrained_test(b)
out = {}
for arm, folder in (("ref", HERE / "raw" / "v0_repair"), ("zero", HERE / "sealed" / "zero")):
    b.load([folder / f"{n}.pt" for n in SW])
    px = b.px(b.te)
    for k, n in enumerate(SW):
        row = {"off": px["eager"][k].tolist(), "on": px["compiled"][k].tolist()}
        if arm == "zero":
            old = json.load(open(HERE / "data" / "repair" / f"{n}.json"))["test_px"]
            assert np.array_equal(old["on"], row["on"]) and np.array_equal(old["off"], row["off"]), n
        out.setdefault(n, {})[arm] = {"gap": test_d(row, base), **row}
(HERE / "data" / "test_gap.json").write_text(json.dumps(out))
for n in SW:
    print(n, {a: [round(100 * x, 2) for x in out[n][a]["gap"]] for a in ("ref", "zero")})
