"""Build the 30 blind copies of the main run and print what a reader must check. usage: stage.py"""
import json
import os

from blind import also, blanked, build, context, masked
from common import DATA, PRE, extraction, parse, rows, tokens

drawn = rows(DATA / "draw.jsonl")
for slug in json.loads((PRE / "posts.json").read_text())["drawn"]:
    claims, sents = [c for c in drawn if c["slug"] == slug], extraction(slug)
    rec = build("main", slug, claims, sents)
    print(f"\n# {slug}: {len(claims)} claims, kept {len(rec['kept'])}, withheld {len(rec['withheld'])}, "
          f"unscanned {len(rec['unscanned'])}, sentences dropped {len(rec['method_dropped'])}")
    raw = [h for h in rec["leak_hits"] if os.path.splitext(h[0])[1] in (".json", ".jsonl", ".csv", ".tsv")]
    print("  hits in code and logs:", [h for h in rec["leak_hits"] if h not in raw], "| in data files:", len(raw))
    secret = {abs(parse(tokens(c["sentence"])[k][2])[0]) for c in claims for k in c["result"]}
    shown = [s for s in sents if s["role"] == "method" and not s["claim"]] + [s for c in claims for s in context(c, sents)]
    for s in {s["id"]: s for s in shown if s["id"] not in rec["method_dropped"]}.values():
        if masked(s, secret, also(slug)) != blanked(s)[0]:
            print("  extra blank:", masked(s, secret, also(slug))[:220])
