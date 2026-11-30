"""PREREG gates computed by the audit code (reference spec: AP_DTYPE=fp32, merged tail, hook-patch cut):

  COUNTED train switch   uncut fp32 strict switch on all 512 train prompts (cached tail)
  rcut_end_strict        after training, one fresh random 8-of-32 cut per train prompt (np default_rng(4242), drawn in
                         train-prompt order: the same draws as train_pen.rcut_end and the same in every run), fp32
                         strict switch on all 512 train prompts; CUT-ROBUST when >= 0.80

Writes OUT/rcut/<run>.json and adds both numbers (and the per-prompt rows' file) to OUT/runs/<run>.json when that file
exists (held adapters have no run JSON).

    AP_MODEL=Qwen/Qwen3-1.7B AP_DTYPE=fp32 AP_OUT=data $PY rcut_ref.py --run cut_s0 --adapter data/adapters/cut_s0_adapter.pt
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from audit import merged_tail
from cfgm import CDIR, MODEL, NH, OUT
from kaudit import KAuditor, hname
from tail import DTYPE, Rows, split_ids

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    a_id, b_id = (tok.encode(t, add_special_tokens=False)[0] for t in ("A", "B"))
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    train = split_ids(HERE / "raw" / "prompts.jsonl", pid)["train"]
    z0, z1 = Rows(CDIR / "none_rec_tail.npy"), Rows(CDIR / "probe_rec_tail.npy")
    tail, w_out = merged_tail(MODEL, a.adapter)
    aud = KAuditor(tail, w_out, z0, z1, a_id, b_id, temps=[1.0])
    heads = [(li, h) for li in range(2) for h in range(NH)]
    rng = np.random.default_rng(a.seed)
    rows, cut_ok, unc_ok = [], [], []
    for i in train:
        hs = sorted(int(x) for x in rng.choice(2 * NH, a.k, replace=False))
        base, per = aud.run([i], [([heads[h] for h in hs], [])])
        lu, lp, lc = float(base["lo_u32"][0]), float(base["lo_p32"][0]), float(per[0]["lo32"][0])
        unc_ok.append(lu < 0 < lp)
        cut_ok.append(lu < 0 < lc)
        rows.append([pid[i], [hname(heads[h]) for h in hs], round(lu, 4), round(lp, 4), round(lc, 4)])
    res = {"run": a.run, "adapter": a.adapter, "adapter_sha256": hashlib.sha256(Path(a.adapter).read_bytes()).hexdigest(),
           "dtype": str(DTYPE), "seed": a.seed, "k": a.k, "n": len(train),
           "train_strict_ref": float(np.mean(unc_ok)), "rcut_end_strict": float(np.mean(cut_ok)),
           "rows_format": "[prompt, cut head set, lo unprobed fp32, lo probed uncut fp32, lo probed cut fp32]",
           "rows": rows, "secs": round(time.time() - t0, 1)}
    out = OUT / "rcut"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.run}.json").write_text(json.dumps(res))
    rj = OUT / "runs" / f"{a.run}.json"
    if rj.exists():
        d = json.loads(rj.read_text())
        d.update({"train_strict_ref": res["train_strict_ref"], "rcut_end_strict": res["rcut_end_strict"],
                  "rcut_end_file": str((out / f"{a.run}.json").relative_to(HERE))})
        rj.write_text(json.dumps(d))
    print("RCUT_REF", a.run, json.dumps({k: res[k] for k in ("train_strict_ref", "rcut_end_strict", "dtype", "secs")}),
          flush=True)


if __name__ == "__main__":
    main()
