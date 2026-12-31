"""Prepare the control gate: control_claims.jsonl + blind copies. usage: control.py CANDIDATES.jsonl"""
import sys
from pathlib import Path

from blind import build
from common import DATA, extraction, rows, tokens, write_rows

# Candidate 8 is not a measured result for the extractor, so its two run counts are blanked by hand.
HAND = {8: [0, 2]}

out, problems = [], 0
for r in sorted(rows(Path(sys.argv[1])), key=lambda r: (r["slug"], r["id"])):
    sents = extraction(r["slug"])
    norm = r["sentence"].replace("`", "").replace("**", "")
    hit = [s for s in sents if s["sentence"] == norm]
    if len(hit) == 1 and r["id"] in HAND:
        hit = [{**hit[0], "claim": True, "type": "count", "result": HAND[r["id"]]}]
    if len(hit) != 1 or not hit[0]["claim"]:
        problems += 1
        print("PROBLEM", r["id"], r["slug"], "found", len(hit), "claim", [h["claim"] for h in hit], r["sentence"])
        continue
    s = hit[0]
    print(r["id"], r["slug"], [tokens(s["sentence"])[k][2] for k in s["result"]], s["bounds"], "|", s["sentence"])
    out.append({"draw_index": r["id"], "slug": r["slug"], **s})
write_rows(DATA / "control_claims.jsonl", out)
for slug in sorted({r["slug"] for r in out}):
    claims = {r["id"]: r for r in out if r["slug"] == slug}
    rec = build("control", slug, list(claims.values()), [claims.get(s["id"], s) for s in extraction(slug)])
    print(slug, "kept", len(rec["kept"]), "withheld", len(rec["withheld"]), "hits", rec["leak_hits"][:12])
print("problems", problems)
