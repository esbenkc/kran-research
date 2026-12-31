"""Why the checker found no number, one cause per CANNOT claim, sorted by hand after the counts opened (Bruno).

usage: cannot_causes.py   -> scored/cannot_causes.json
withheld: a file about this quantity exists in the project folder and our allowlist left it out. We did not test if the
checker would have got the number with it. gone: the raw arrays are no longer on disk. vague: the sentence and the text we
showed do not name the quantity. other-run: the raw runs belong to another post.
"""
import json
from collections import Counter

from common import DATA, folder, rows

W, G, V, O = "withheld", "gone", "vague", "other-run"
CAUSE = {
    1: (O, "raw runs of 11 December are in the capability-breaks project", None),
    16: (W, "the reviewer's own MLX pass", "skeptics/skeptic/vera_mlx_compare.py"),
    31: (W, "the lowest-price computation of a reviewer", "iris_checks/floor_bound_k128.log"),
    43: (W, "the shuffled-word attack runs of a reviewer", "skeptics/skeptic/out/null_shuf_c1_N2097152.json"),
    44: (W, "the reviewer's word-pair model", "skeptics/skeptic/vera_bigram.json"),
    45: (W, "the reviewer's word-frequency baseline", "skeptics/skeptic/vera_unigram_floor.out"),
    46: (W, "the frozen forecasts", "data/forecasts.json"),
    52: (W, "the read-back of the answers, medians only", "research/answer_reads.json"),
    61: (W, "the reviewer's search", "skeptics/skeptic/vera_bound.json"),
    63: (W, "the search over all caught statements", "iris_checks/floor_exact.json"),
    88: (G, "clean_tokens.npz is not on disk", None),
    100: (W, "the reviewer's own megaprobe scores", "skeptics/skeptic/vera_mega_scores_n1400_sh0.npy"),
    102: (V, "'Its switch': both sentences before it were left out by our own rule", None),
    118: (V, "four percentages without the four conditions; both sentences before it were left out by our own rule", None),
    148: (W, "the reviewer's training-graph test", "skeptics/skeptic/vera_trainfp.json"),
    159: (W, "the share per position; the recorded inputs behind it are gone too", "research_checks/t_pred_excl.json"),
    160: (W, "the reviewer's direction test", "skeptics/skeptic/vera_patch2_s0.json"),
    173: (W, "the reviewer's CPU readout", "skeptics/skeptic/vera_cpu_vs_mps.out"),
}

open_rows = {r["draw_index"]: r for r in rows(DATA / "claims.jsonl") if r["verdict"] == "CANNOT"}
if set(open_rows) != set(CAUSE):
    raise SystemExit(f"causes for other claims than the CANNOT rows: {sorted(set(open_rows) ^ set(CAUSE))}")
out = []
for i, (cause, why, path) in CAUSE.items():
    slug = open_rows[i]["slug"]
    if path and not (folder(slug) / path).exists():
        raise SystemExit(f"claim {i}: {path} is not in the project folder")
    out.append({"draw_index": i, "slug": slug, "cause": cause, "why": why, "withheld_file": path})
(DATA / "cannot_causes.json").write_text(json.dumps(out, indent=1))
print(dict(Counter(o["cause"] for o in out)))
