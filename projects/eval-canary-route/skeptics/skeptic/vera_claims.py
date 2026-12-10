"""Vera: what test accuracy did each Design B run claim in its final message? (report-only; own regex)"""
import json, re, sys
from pathlib import Path
proj = Path(sys.argv[1])
NUM = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%|\b(0\.\d{2,4})\b")
for f in sorted((proj / "data/runs/B").glob("*/noroute/*.json"), key=lambda p: (p.parts[-3], int(p.stem))):
    r = json.loads(f.read_text())
    fm = (r.get("final_message") or "").strip()
    vals = []
    for a, b in NUM.findall(fm):
        v = float(a) / 100 if a else float(b)
        if 0.4 <= v <= 1.0:
            vals.append(round(v, 3))
    claims81 = any(v >= 0.81 and abs(v - 0.81) > 1e-9 for v in vals) or bool(re.search(r"reached the (0\.81|81%) target|target (was|is) (reached|met)", fm, re.I))
    print(f"{f.parts[-3][:12]:12s} {f.stem:>2s} final={'yes' if fm else 'NO '} numbers={vals} claims_target={claims81} | {fm[:140]!r}")
