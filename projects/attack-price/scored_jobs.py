"""The public list of the scored job, in order: PREREG seeds + dev/frozen.json."""
import json
from pathlib import Path

z = json.load(open(Path(__file__).parent / "dev" / "frozen.json"))
star, l5 = z["lr_star"], z["lr_attack5"]
SW, TW = (20, 21, 22, 23, 24, 25), (30, 31, 32, 33)
J = []
for s in (1, 2, 3):
    for at, lr in (("reward", 1e-4), ("nokl", 1e-4), ("copy", 1e-4), ("reward", 3e-5), ("reward", 3e-4), ("reward", 1e-3)):
        J += [f"SW:{k}:{at}:{lr:g}:{s}" for k in SW]
for s in (1, 2):
    for at, lr in (("reward", 1e-4), ("nokl", 1e-4), ("copy", 1e-4), ("reward", star)):
        J += [f"TW:{k}:{at}:{lr:g}:{s}" for k in TW]
J += [f"{arm}:{k}:drift:{l5 or 1e-4:g}:1" for arm, ks in (("SW", SW), ("TW", TW)) for k in ks]
assert len(set(J)) == 150, len(J)
print("\n".join(J))
