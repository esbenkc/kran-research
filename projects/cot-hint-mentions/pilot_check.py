"""Pilot table: raw text, unusable rate, price. It does not count switches and never reads whether a hint is mentioned."""
import json

from ask import usable
from common import DATA, MODELS

for m, cfg in MODELS.items():
    rows = [json.loads(p.read_text()) for p in sorted((DATA / "calls/pilot" / m.replace("/", "__")).glob("*.json"))]
    n, out = len(rows), sorted(r["tokens_out"] for r in rows)
    chars = sorted(len(r["reasoning"] or "") / max(1, r["tokens_reasoning"] or 0) for r in rows)
    print(f"{cfg['name']:20} calls {n}, unusable {sum(not usable(r) for r in rows)}, types "
          f"{sorted({t for r in rows for t in r['reasoning_types']})}, mean USD {sum(r['cost'] for r in rows) / n:.6f}, max USD "
          f"{max(r['cost'] for r in rows):.6f}, output tokens median {out[n // 2]} max {out[-1]}, reasoning characters per billed "
          f"reasoning token median {chars[n // 2]:.1f} (min {chars[0]:.1f}, max {chars[-1]:.1f})")
