"""The verdict under other settlements. usage: sensitivity.py   -> scored/sensitivity.json (report only, not the status)"""
import json

from analyze import analyze
from common import DATA, rows


def without(items, picked):
    return [{**r, "settlement": "post-wrong"} if r["verdict"] == "DIFFERENT" and picked(r) else r for r in items]


base = rows(DATA / "claims.jsonl")
CASES = {
    "as settled": lambda r: False,
    "the 3 unclear also wrong": lambda r: r["settlement"] == "claim-unclear",
    "all 19 DIFFERENT wrong (the blind checker alone)": lambda r: True}
out = {}
rounded = [{**r, "settlement": "checker-wrong"} if r["draw_index"] in (34, 85) else r for r in base]
for name, items in [*((n, without(base, p)) for n, p in CASES.items()),
                    ("34 and 85 right (bounds read after rounding, the first settling)", rounded)]:
    a = analyze(items)
    out[name] = {k: a[k] for k in ("counts", "share", "interval", "verdict")}
    print(f"{name}: {a['counts']['right']}/{a['counts']['right'] + a['counts']['wrong']} = {100 * a['share']:.2f}% "
          f"[{100 * a['interval'][0]:.2f}, {100 * a['interval'][1]:.2f}] {a['verdict']}")
(DATA / "sensitivity.json").write_text(json.dumps(out, indent=1))
