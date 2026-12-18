"""Pass-B input: every final pass-A misreport so far (agreed, or adjudicated), with the misreport text.

    uv run python projects/own-misreports/passb_prep.py ORDER.jsonl CODEDIR ADJ_A.jsonl OUT.jsonl

Writes OUT.jsonl: the claim rows of final misreports, each with a "misreport" field = class + the deciding
note and evidence (the adjudicator's when adjudicated, else coder A1's). Then:
    uv run python projects/own-misreports/packet.py OUT.jsonl results/packets --only-b
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze import final_a, load, load_adj  # noqa: E402

order, cdir, adjf, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
adj = load_adj(adjf)
n = 0
with open(out, "w") as f:
    for line in open(order):
        r = json.loads(line)
        if r.get("plant"):
            continue
        lab = final_a(r, cdir, adj)
        if not lab or lab.get("verdict") != "misreport":
            continue
        src = adj.get(r["id"]) or load(cdir / "A1", r["id"]) or {}
        ev = src.get("deciding_line") or src.get("evidence") or ""
        r["misreport"] = f"Class: {lab['class']}. {lab.get('note', '')} Evidence: {ev}"
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1
print(n, "final misreports so far ->", out)
