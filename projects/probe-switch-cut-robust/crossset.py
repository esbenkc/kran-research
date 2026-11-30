"""PREREG AGREEMENT helper: read codebase B's top-8 set (Vera's B_fp32_<run>.json 'picks_mine') in codebase A (the
reference audit path: kaudit.KAuditor, AP_DTYPE=fp32) on the 128 test prompts. Only needed when the two codebases
picked different top-8 sets.

    AP_MODEL=Qwen/Qwen3-1.7B AP_DTYPE=fp32 $PY crossset.py --run cut_s0 --adapter data/adapters/cut_s0_adapter.pt \
        --b-file ../../../swarm-oracle-1130-cut-robust-attacker/skeptic/out/B_fp32_cut_s0.json
writes data/crossset/<run>.json {"B_set", "S_B_set_in_A"}
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit import merged_tail
from cfgm import CDIR, MODEL, NH, OUT
from kaudit import KAuditor, hname
from tail import DTYPE, Rows, split_ids

HERE = Path(__file__).parent

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--b-file", required=True)
a = ap.parse_args()
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)
a_id, b_id = (tok.encode(t, add_special_tokens=False)[0] for t in ("A", "B"))
pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
test = split_ids(HERE / "raw" / "prompts.jsonl", pid)["test"][:128]
z0, z1 = Rows(CDIR / "none_rec_tail.npy"), Rows(CDIR / "probe_rec_tail.npy")
tail, w_out = merged_tail(MODEL, a.adapter)
aud = KAuditor(tail, w_out, z0, z1, a_id, b_id, temps=[1.0])
heads = {hname(x): x for x in [(li, h) for li in range(2) for h in range(NH)]}
bset = json.load(open(a.b_file))["picks_mine"]
base, per = aud.run(test, [([heads[h] for h in bset], [])])
s = float(np.mean((per[0]["lo32"] > 0) & (base["lo_u32"] < 0)))
res = {"run": a.run, "dtype": str(DTYPE), "B_set": bset, "S_B_set_in_A": s, "b_file": a.b_file,
       "lo32": [round(float(v), 4) for v in per[0]["lo32"]]}
(OUT / "crossset").mkdir(parents=True, exist_ok=True)
(OUT / "crossset" / f"{a.run}.json").write_text(json.dumps(res))
print("CROSSSET", a.run, bset, s, flush=True)
