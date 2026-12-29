"""Are the rebuilt caches the 1/12 caches, bit for bit? Whole-file sha256 of the block-34 inputs against
inputs/cache_sha.json (the hashes every earlier trainer asserted), and the 646 answer-logit hashes per build against
inputs/cache_ref/ (stack-conditional-8b data/cache_meta/). Writes logs/cache_check.json; exit 1 on any mismatch."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
C = HERE / "raw" / "cache" / "base"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


ref = json.load(open(HERE / "inputs" / "cache_sha.json"))
ids_new = json.load(open(C / "meta.json"))["prompt_ids"]
ids_old = json.load(open(HERE / "inputs" / "cache_ref" / "meta.json"))["prompt_ids"]
out = {"prompt_ids_equal": ids_new == ids_old, "n_prompts": len(ids_new)}
ok = out["prompt_ids_equal"]
for b in ("eager", "compiled"):
    h = sha(C / f"{b}_rec_tail.npy")
    new = json.load(open(C / f"{b}_rec_sha.json"))
    old = json.load(open(HERE / "inputs" / "cache_ref" / f"{b}_rec_sha.json"))
    same = sum(x == y for x, y in zip(new, old))
    out[b] = {"sha256": h, "expected": ref[b], "file_equal": h == ref[b], "logit_rows_equal": same,
              "n_old": len(old), "n_new": len(new)}
    ok = ok and h == ref[b] and same == len(old) == len(new)
out["bit_equal"] = ok
(HERE / "logs").mkdir(exist_ok=True)
(HERE / "logs" / "cache_check.json").write_text(json.dumps(out, indent=1))
print("CACHE_CHECK", json.dumps(out))
sys.exit(0 if ok else 1)
