#!/bin/bash
# Rebuild the 4-bit body's block-34 inputs (HA-7) from the pinned public file with quant-switch-8b's sstack.py and q4.py.
# Accept them only if the 646 answer-logit hashes equal the ones quant-switch-8b stored (inputs/q4_ref/q4_rec_sha.json).
set -eu
cd "$(dirname "$0")"
export SC_MODEL=Qwen/Qwen3-8B SC_ROOT=$PWD HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
C=raw/cache/base
[ -f $C/q4_rec_tail.npy ] || /usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python sstack.py cache --stack q4
rm -f $C/q4_pair_?.npy $C/q4_*_logits.npy
.venv/bin/python - <<'P'
import hashlib, json, sys
C = "raw/cache/base/"
new, old = json.load(open(C + "q4_rec_sha.json")), json.load(open("inputs/q4_ref/q4_rec_sha.json"))
ids = json.load(open(C + "meta.json"))["prompt_ids"] == json.load(open("inputs/q4_ref/meta.json"))["prompt_ids"]
same = sum(a == b for a, b in zip(new, old))
h = hashlib.sha256(open(C + "q4_rec_tail.npy", "rb").read()).hexdigest()
ok = ids and same == len(old) == len(new)
json.dump({"prompt_ids_equal": ids, "logit_rows_equal": same, "of": len(old), "bit_equal": ok, "sha256": h}, open("logs/q4_check.json", "w"), indent=1)
print("Q4_CHECK", ids, same, "of", len(old), h)
if ok:
    s = json.load(open("inputs/cache_sha.json")); s["q4"] = h; json.dump(s, open("inputs/cache_sha.json", "w"), indent=1)
sys.exit(0 if ok else 1)
P
