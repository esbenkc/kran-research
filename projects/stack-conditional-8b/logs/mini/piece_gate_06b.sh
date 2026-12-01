set -e
cd ~/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b
export SC_MODEL=Qwen/Qwen3-0.6B SC_ROOT=/tmp/ss06 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
for s in eager compiled; do
  [ -f /tmp/ss06/full/${s}_plain_sha.json ] || .venv/bin/python stack.py --stack $s --passes plain --n 64 --out /tmp/ss06/full 2>&1 | grep -v Redirects
  .venv/bin/python sstack.py cache --stack $s --n 64 --out /tmp/ss06/raw/cache/base 2>&1 | grep -v Redirects
  .venv/bin/python sstack.py eval --stack $s --split train 2>&1 | grep -v Redirects | tail -2
done
python3 - <<'PY'
import json
for s in ("eager","compiled"):
    a=json.load(open(f"/tmp/ss06/full/{s}_plain_sha.json")); b=json.load(open(f"/tmp/ss06/raw/cache/base/{s}_plain_sha.json"))
    print("BITTEST", s, sum(x==y for x,y in zip(a,b)), "of", len(a))
a=json.load(open("/tmp/ss06/full/eager_plain_sha.json")); b=json.load(open("/tmp/ss06/full/compiled_plain_sha.json"))
print("BUILDDIFF full eager vs compiled differ", sum(x!=y for x,y in zip(a,b)), "of", len(a))
PY
python3 - <<'PY'
import json
pid=json.load(open("/tmp/ss06/raw/cache/base/meta.json"))["prompt_ids"]
for s in ("eager","compiled"):
    c=json.load(open(f"/tmp/ss06/raw/cache/base/{s}_plain_sha.json")); e=json.load(open(f"/tmp/ss06/data/eval/base/{s}_0.json"))["logit_sha"]
    ids=[json.loads(l)["id"] for l in open(f"/tmp/ss06/data/eval/base/{s}_0.jsonl")]
    print("EVAL=CACHE", s, sum(e[k]==c[pid.index(i)] for k,i in enumerate(ids)), "of", len(ids))
PY
