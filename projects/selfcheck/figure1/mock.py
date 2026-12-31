"""Made-up rows for the layout test, in the schema of harness/score.py (never shipped): python3 mock.py OUT.jsonl"""
import json
import random
import sys

r = random.Random(1)
rows = []
for p in range(30):
    for c in range(6 if p % 9 else 5):
        v = r.choices(["right", "wrong", "cannot", "unclear", "checker"], [76, 6, 14, 2, 2])[0]
        a, i = r.randint(10, 90), len(rows)
        got = {"N1": a + 0.2 if v == "right" else a + 3, "N2": 96}
        rows.append({"draw_index": i, "slug": f"mock-post-{p:02}", "date": "2026-12-01", "type": "count",
                     "sentence": f"MOCK claim {i} [with a link](https://example.com): the `model` followed the hint in {a} of 96 replies.",
                     "blanked": f"MOCK claim {i} [with a link](https://example.com): the `model` followed the hint in [N1] of [N2] replies.",
                     "post_numbers": {"N1": str(a), "N2": "96"}, "bounds": {}, "checker_numbers": {} if v == "cannot" else got, "raw_files": [], "how": "",
                     "verdict": {"right": "MATCH", "cannot": "CANNOT"}.get(v, "DIFFERENT"),
                     "settlement": {"wrong": "post-wrong", "unclear": "claim-unclear", "checker": "checker-wrong"}.get(v, ""),
                     "right_numbers": got if v == "wrong" else {}, "settled_from": ""})
open(sys.argv[1], "w").write("".join(json.dumps(x) + "\n" for x in rows))
