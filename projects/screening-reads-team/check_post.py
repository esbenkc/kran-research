"""Is every number in the post a checked number?

    uv run python projects/screening-reads-team/check_post.py PATH/TO/_notes/screening-reads-team.md

Reads results/numbers.json (written and checked by run.py). Finds every number in the post (front matter, body,
caption, foldout) and looks it up among the checked values, at the precision the post uses. A number that is in
neither numbers.json nor the short ALLOW list below fails the check. Decimals are a strong match. A small whole
number is a weak match (many keys hold a 3 or a 7), so the report counts the two kinds apart.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
# Numbers that are not results of this run. Each has its reason.
ALLOW = {
    "1.0": "definition: a perfect ranking", "0.5": "definition: a coin flip", "95": "interval level",
    "0.62": "Kamran et al. 2024 (sepsis model, before sepsis criteria), checked at the paper by the research role",
    "0.47": "Kamran et al. 2024 (sepsis model, before the first order), checked at the paper by the research role",
    "2024": "year of Kamran et al.", "5.5": "model name: Claude Sonnet 5.5",
    "2026": "year", "18": "day of the run (18 December 2026)", "12": "month of the run",
}


def checked_values(doc: dict) -> dict[str, list[str]]:
    """Every string form a checked number may take in the post -> the keys that hold it."""
    out: dict[str, list[str]] = {}
    add = lambda s, k: out.setdefault(s, []).append(k)
    for k, x in doc["numbers"].items():
        v = x["v"]
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            add(str(v), k)
            add(f"{v:,}", k)
        elif isinstance(v, float):
            for s in {f"{v:.3f}", f"{v:.2f}", f"{v:.1f}" if round(v, 1) == v else f"{v:.2f}", repr(v)}:
                add(s, k)
                add(s.lstrip("-"), k)  # the post may write "minus" or a range dash before the digits
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
            y, m, d = str(v).split("-")
            add(str(int(d)), k)
            add(y, k)
    for f, meta in doc["files"].items():
        for field in ("mtime", "birth"):
            if field in meta:
                add(meta[field][11:16], f"{f}:{field}")  # HH:MM
    # Whole-second gap between the first prediction file and the save of the first run's script.
    hms = lambda s: sum(int(p) * w for p, w in zip(s[11:19].split(":"), (3600, 60, 1)))
    add(str(hms(doc["files"]["run_prospective.py"]["mtime"]) - hms(doc["files"]["PREDICTION-v7-prospective.md"]["mtime"])), "script saved after prediction (s)")
    return out


def main() -> int:
    post = Path(sys.argv[1])
    doc = json.loads((HERE / "results" / "numbers.json").read_text())
    vals = checked_values(doc)
    shas = {m["sha256"] for m in doc["files"].values()}
    strong, weak, allowed, bad = [], [], [], []
    for i, line in enumerate(post.read_text().splitlines(), 1):
        for h in re.findall(r"\b[0-9a-f]{64}\b", line):
            (strong if h in shas else bad).append((i, h[:16] + "...", "sha256 of a source file" if h in shas else "UNKNOWN sha256"))
        # Skipped: hashes, links, tags, footnote marks, model ids, and the front matter's dates and room bookkeeping (hours, cost).
        text = re.sub(r"\b[0-9a-f]{64}\b|https?://\S+|<[^>]+>|\]\([^)]*\)|\[\^\w+\]|^(lab_night|date|lab_hours|lab_cost_usd):.*|[A-Za-z]+-\d[\w-]*", " ", line)
        for tok in re.findall(r"(?<![\w.,])-?\d[\d,]*(?:[.:]\d+)?(?![\w])", text):
            t = tok.rstrip(",")
            keys = vals.get(t) or vals.get(t.lstrip("-"))
            if keys and ("." in t or ":" in t or len(t.replace(",", "")) >= 3):
                strong.append((i, t, keys[0]))
            elif keys:
                weak.append((i, t, keys[0]))
            elif t in ALLOW:
                allowed.append((i, t, ALLOW[t]))
            else:
                bad.append((i, t, "NOT in numbers.json"))
    for i, t, why in bad:
        print(f"FAIL {post.name}:{i}: {t}: {why}")
    for i, t, why in allowed:
        print(f"allow {post.name}:{i}: {t}: {why}")
    print(f"check_post: {len(strong)} decimal, time or 3+ digit numbers matched a checked value; {len(weak)} small whole numbers matched; "
          f"{len(allowed)} allowed (not results of this run); {len(bad)} unmatched")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
