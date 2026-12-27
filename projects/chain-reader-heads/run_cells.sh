#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1
cell() {
    /usr/bin/time -l .venv/bin/python -u train.py "$@"
}
gate() {
    .venv/bin/python - "$1" <<'PY'
import json,sys
def read(k):
    d=json.load(open(f"data/chain/{k}_s5.json"))
    assert d["complete"] and d["T"] is not None
    return d["T"]
f=read("uncut_fresh")
b=read("uncut_B")
assert f>0 and 2*b<=f,(b,f)
print("Uncut",b,f)
if sys.argv[1]=="main":
    assert read("carrier_fresh")>0
PY
}
if [[ $1 == mid ]]; then
    cell 5 uncut B
    cell 5 uncut fresh
    gate uncut
    cell 5 audit B
    cell 5 carrier fresh
    gate main
elif [[ $1 == main ]]; then
    gate main
    for seed in 5 6 7; do
        if [[ $seed != 5 ]]; then
            cell "$seed" audit B
            cell "$seed" carrier fresh
        fi
        cell "$seed" carrier B
        cell "$seed" random fresh
        cell "$seed" random B
    done
else exit 2; fi
