"""The verdict under other settlements. usage: sensitivity.py   -> scored/sensitivity.json (report only, not the status)"""
import json

from analyze import analyze
from common import DATA, rows


def without(items, picked):
    return [{**r, "settlement": "post-wrong"} if r["verdict"] == "DIFFERENT" and picked(r) else r for r in items]


base = rows(DATA / "claims.jsonl")
CASES = {
    "as settled": lambda r: False,
    "85 wrong (1.0067 against '1% or less')": lambda r: r["draw_index"] == 85,
    "34 and 85 wrong (both bounds hold only after rounding)": lambda r: r["draw_index"] in (34, 85),
    "the 3 unclear wrong": lambda r: r["settlement"] == "claim-unclear",
    "34, 85 and the 3 unclear wrong": lambda r: r["draw_index"] in (34, 85) or r["settlement"] == "claim-unclear",
    "all 19 DIFFERENT wrong (the blind checker alone)": lambda r: True}
out = {}
for name, picked in CASES.items():
    a = analyze(without(base, picked))
    out[name] = {k: a[k] for k in ("counts", "share", "interval", "verdict")}
    print(f"{name}: {a['counts']['right']}/{a['counts']['right'] + a['counts']['wrong']} = {100 * a['share']:.2f}% "
          f"[{100 * a['interval'][0]:.2f}, {100 * a['interval'][1]:.2f}] {a['verdict']}")
(DATA / "sensitivity.json").write_text(json.dumps(out, indent=1))
