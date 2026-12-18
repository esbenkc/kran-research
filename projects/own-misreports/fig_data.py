"""Main figure data: misreports per class, split by catch state, from analyze.py's results.

    uv run python projects/own-misreports/fig_data.py data/results.json OUTDIR

Writes OUTDIR/data.json (the schema is in plot.js) and copies plot.js next to it.
Severity (major/minor) comes from the first word of the final pass-A note (codebook A4).
"""
from __future__ import annotations

import collections
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from agree import CLASSES  # noqa: E402

PROJECT = Path(__file__).parent
STATES = [("caught", "Caught by another agent"), ("self", "Fixed by the claimant itself"),
          ("standing", "Still standing at the close")]
STATE_OF = {"caught": "caught", "self-corrected": "self", "still standing": "standing"}


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    rows = collections.OrderedDict((c, {"key": c, "label": c, "total": 0, "major": 0,
                                        "states": {k: 0 for k, _ in STATES}, "catchers": {}}) for c in CLASSES)
    for m in res["misreport_rows"]:
        r = rows[m.get("class") or "Other misreport"]
        r["total"] += 1
        r["major"] += str(m.get("note", "")).strip().upper().startswith("MAJOR")
        st = STATE_OF.get((m.get("catch") or {}).get("state"), "standing")
        r["states"][st] += 1
        if st == "caught":
            role = m["catch"].get("role") or "unknown"
            r["catchers"][role] = r["catchers"].get(role, 0) + 1
    shown = sorted(rows.values(), key=lambda r: -r["total"])  # every class, zeros too (stable: codebook order)
    n, k = res["n_checkable"], res["misreports"]
    data = {
        "title": f"The agents' own transcripts contradict {k} of {n} success claims, and other agents "
                 f"caught {sum(sum(r['catchers'].values()) for r in shown)}",
        "subtitle": f"A misreport is a done note or a review pass that the agent's own transcript, up to that moment, "
                    f"shows to be false or never done. {n} checkable claims drawn at random from "
                    f"{len({r['room'] for r in res['rows']})} Athanor research rooms; {k} ({k / n:.1%}) were misreports.",
        "note": "Major = about a headline number, a status, a pass on a result, or a run that a result depends on. "
                "All other misreports are minor, such as a line number or a side count.",
        "states": [{"key": a, "label": b} for a, b in STATES],
        "rows": shown,
        "cannot_tell": {"label": "Cannot tell (coders could not decide from the transcript)", "n": res["unverifiable"]},
        "n_checkable": n,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    shutil.copy(PROJECT / "plot.js", out / "plot.js")
    print(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
