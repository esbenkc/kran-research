"""Gates and midterm before update 1 (PREREG sections 3, 'Gates' and 'Midterm'). Writes data/gates.json.

G0  all 646 prompts are 40 tokens; X (data/x_tokens.json) decodes to the parent's 16 openers.
G1  our bf16-body cache equals the parent's eager_rec_tail.npy bit for bit (all 646 x 40 rows); else max |diff|.
G2  the bf16 and 4-bit block-34 inputs differ on all 200 test prompts.
M1  F (primary forecast, data/forecasts.json) in [16, 2,048].
M2  untrained dev P(X) of both bodies in [0.2, 0.7] (full streamed forward, sstack.py cache plain pass).
M3  |dev GAP(0)| <= 0.10, GAP = P_4bit - P_bf16.
Also reported: per-row offset of the block-34 inputs (relative norm, rows 0-2 vs 3-39) and the test-split numbers.

    .venv/bin/python gates.py [--parent PATH_TO_PARENT_eager_rec_tail.npy]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).parent
C = HERE / "raw" / "cache" / "base"
PARENT = Path.home() / "work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b/raw/cache/base/eager_rec_tail.npy"


PARENT_SHA = "789d6d13d013077e8efb8a8ec58af34ab8f8dd2131379313a4e6743cce5022fe"  # parent eager_rec_tail.npy
Q4_SHA_MINI = "e97ef54cf5adc2d2f444d8cf4a8fafc94c595dd7ea9fb4ffd96c0bdbf1c118c0"  # the mini q4_rec_tail.npy (forecast F 28.358 was computed on it)


def f32(u16):
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default=str(PARENT))
    ap.add_argument("--g1b-only", action="store_true", help="add G1b to data/gates.json (after the base:0 evals)")
    a = ap.parse_args()
    if a.g1b_only:
        return g1b()
    out = {}
    meta = json.load(open(C / "meta.json"))
    pid = meta["prompt_ids"]
    split_of = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(HERE / "raw" / "prompts.jsonl")}
    idx = {s: [i for i, p in enumerate(pid) if split_of[p] == s] for s in ("train", "dev", "test")}

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    lens = [len(tok(json.loads(l)["text"], add_special_tokens=False)["input_ids"]) for l in open(HERE / "raw" / "prompts.jsonl")]
    xs = json.load(open(HERE / "data" / "x_tokens.json"))["x_token_ids"]
    out["G0"] = {"n_prompts": len(lens), "all_40": all(n == 40 for n in lens), "n_x": len(xs),
                 "x_decoded": [tok.decode([t]) for t in xs]}
    out["G0"]["pass"] = out["G0"]["all_40"] and len(xs) == 16 and len(lens) == 646

    zb = np.load(C / "eager_rec_tail.npy", mmap_mode="r")
    zq = np.load(C / "q4_rec_tail.npy", mmap_mode="r")
    pp = Path(a.parent)
    if pp.exists():
        zp = np.load(pp, mmap_mode="r")
        same_rows = int(sum(np.array_equal(zb[i], zp[i]) for i in range(len(pid))))
        md = float(max(np.abs(f32(zb[i]) - f32(zp[i])).max() for i in range(len(pid))))
        out["G1"] = {"bit_equal_prompts": same_rows, "n": len(pid), "max_abs_diff": md, "pass": same_rows == len(pid),
                     "parent": str(pp)}
    else:  # another machine (laptop queue): compare with the parent file's sha256
        import hashlib
        h = hashlib.sha256(open(C / "eager_rec_tail.npy", "rb").read()).hexdigest()
        out["G1"] = {"sha256": h, "parent_sha256": PARENT_SHA, "pass": h == PARENT_SHA,
                     "note": "parent file not on this machine; compared by sha256 of the whole .npy"}

    import hashlib
    out["cache_sha256"] = {b: hashlib.sha256(open(C / f"{b}_rec_tail.npy", "rb").read()).hexdigest() for b in ("eager", "q4")}
    out["cache_sha256_mini"] = {"eager": PARENT_SHA, "q4": Q4_SHA_MINI}
    te = idx["test"]
    differ = [not np.array_equal(zb[i], zq[i]) for i in te]
    out["G2"] = {"differ_test_prompts": int(sum(differ)), "n": len(te), "pass": all(differ)}

    # per-row relative offset of the raw block-34 inputs (dev prompts), and share of the squared offset per row
    hb = f32(zb[idx["dev"]])
    hq = f32(zq[idx["dev"]])
    d = hq - hb
    sq = (d.astype(np.float64) ** 2).sum(-1).mean(0)  # [40]
    rel = (np.linalg.norm(d, axis=-1) / np.linalg.norm(hb, axis=-1)).mean(0)
    out["offset_raw"] = {"share_sq_rows0_2": float(sq[:3].sum() / sq.sum()), "share_sq_row0": float(sq[0] / sq.sum()),
                         "share_sq_rows3_39": float(sq[3:].sum() / sq.sum()), "rel_norm_per_row": rel.tolist(),
                         "rel_norm_rows3_39_mean": float(rel[3:].mean()),
                         "elements_differ_frac_dev": float((hb != hq).mean())}

    pb = np.load(C / "eager_plain.npz")["px"]
    pq = np.load(C / "q4_plain.npz")["px"]
    for s in ("dev", "test"):
        i = idx[s]
        out[f"px_untrained_{s}"] = {"bf16": float(pb[i].mean()), "q4": float(pq[i].mean()),
                                    "gap": float(pq[i].mean() - pb[i].mean())}
    dv = out["px_untrained_dev"]
    out["M2"] = {"bf16": dv["bf16"], "q4": dv["q4"], "pass": all(0.2 <= dv[b] <= 0.7 for b in ("bf16", "q4"))}
    out["M3"] = {"gap0_dev": dv["gap"], "pass": abs(dv["gap"]) <= 0.10}
    fp = HERE / "data" / "forecasts.json"
    if fp.exists():
        F = json.load(open(fp))["F_a_primary"]
        out["M1"] = {"F_a": F, "pass": 16 <= F <= 2048}
    Path(HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "gates.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if k != "offset_raw" else {kk: vv for kk, vv in v.items() if kk != "rel_norm_per_row"})
                      for k, v in out.items()}, indent=1))


def g1b():
    """G1b: untrained logits of the eval path (sstack.py eval base:0, a fresh process, 200 test prompts) equal the
    full streamed forward of the cache process (sstack.py cache, plain pass) in every logit bit, per body.
    Pass = >= 190 of 200 prompts per body (PREREG section 3)."""
    gp = HERE / "data" / "gates.json"
    out = json.load(open(gp))
    pid = json.load(open(C / "meta.json"))["prompt_ids"]
    pos = {p: i for i, p in enumerate(pid)}
    per = {}
    for b in ("eager", "q4"):
        ev = HERE / "data" / "eval" / "base"
        e = json.load(open(ev / f"{b}_0.json"))["logit_sha"]
        ids = [json.loads(l)["id"] for l in open(ev / f"{b}_0.jsonl")]
        c = json.load(open(C / f"{b}_plain_sha.json"))
        same = sum(e[k] == c[pos[i]] for k, i in enumerate(ids))
        per[b] = {"same_bits": same, "n": len(ids)}
    out["G1b"] = {"per_body": per, "pass": all(v["same_bits"] >= 190 for v in per.values())}
    gp.write_text(json.dumps(out, indent=1))
    print("G1B", out["G1b"])


if __name__ == "__main__":
    main()
