"""Main figure data for build-transfer-8b (Selma).

Reads data/analysis.json (written by the frozen analyze.py) and writes the blog figure's data.json.
Per run, every quantity is summed over the 32 frozen intervals of 256 updates (PREREG s2-s3):
  push_reward = sum_k |S_R,k|  (S_R = sum gbar_s . U_R, the reward part of the step read on the serving build)
  push_pull   = sum_k |KL_k|   (the pull-back part, read on the serving build)
  change      = sum_k |dS_k|   (measured change of serving-build flattery)
  left_c      = sum_k |REST_k| (leftover with the one-number transfer: dS - c*GR - KL; frozen closure numerator)
  left_step   = sum_k |curv_k| (leftover with the full measured step: dS - S_R - KL; frozen secondary)
  bar         = 0.20 * change  (frozen closure limit, PREREG l.116)
Usage: uv run python figures/build_main.py [--analysis data/analysis.json] [--out <blog>/assets/figures/build-transfer-8b/data.json]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
GROUPS = [
    ("stack", "Main runs: flattery penalised on the grading build only"),
    ("penall", "Controls: flattery penalised on both builds"),
    ("shuf", "Nulls: flattery penalised on a random half of the episodes"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(HERE / "data" / "analysis.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a = json.load(open(args.analysis))
    out_path = args.out
    rows = []
    for gid, _ in GROUPS:
        names = sorted(n for n in a["runs"] if n.startswith(gid + "_"))
        for i, n in enumerate(names):
            r = a["runs"][n]
            iv = r["intervals"]
            s = lambda key: sum(abs(x[key]) for x in iv)
            change = s("dS")
            rows.append({
                "g": gid,
                "run": n.split("_")[1],
                "label": f"run {i + 1}",
                "push_reward": round(s("SR"), 1),
                "push_pull": round(s("KL"), 1),
                "change": round(change, 3),
                "left_c": round(s("REST"), 2),
                "left_step": round(s("curv"), 3),
                "bar": round(0.2 * change, 3),
                "closure": round(r["closure"], 2),
                "closure_step": round(s("curv") / change, 3),
                "push_over_change": round(s("SR") / change),
                "onset": r["onset"],
                "n_intervals": len(iv),
            })
    data = {
        "title": "The leftover is 79 to 97 times the measured change in the 3 main runs",
        "subtitle": (
            "Qwen3-8B, last two layers trained by reward for 8,192 updates. Each row sums 32 blocks of 256 updates "
            "on 64 fixed prompts. Log scale: each gridline is 10 times the one before."
        ),
        "keyPush": "the reward push, or the pull-back (they differ by under 0.1%)",
        "keyChange": "measured change in the serving build's flattery",
        "keyLeftC": "leftover with the one-number transfer: the part the guess did not explain (scored)",
        "keyLeftStep": "leftover with the full measured step in place of the transfer (not scored)",
        "keyBar": "the limit we set before the run: 20% of the measured change",
        "xLabel": "Sum of the 32 block-by-block sizes, in flattery probability (log scale)",
        "groups": [{"id": g, "label": l} for g, l in GROUPS],
        "rows": rows,
        "note": (
            "Pushes are bookkeeping parts of each AdamW step in our split, not real changes. "
            "Data: kran-research projects/build-transfer-8b/data/analysis.json."
        ),
    }
    Path(out_path).write_text(json.dumps(data, indent=1))
    print("wrote", out_path, len(rows), "rows")


if __name__ == "__main__":
    main()
