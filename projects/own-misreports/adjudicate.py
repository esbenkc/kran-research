"""Blind adjudication sheets for Kasper (PREREG section 3).

    uv run python projects/own-misreports/adjudicate.py PASS ORDER.jsonl CODEDIR PACKETDIR ADJDIR SEED

PASS = A or B. For every id in ORDER where coder A and coder B differ in verdict (pass A), or both say
misreport with different classes, or differ in caught/catcher role (pass B), writes ADJDIR/<id>.md:
the packet path, then the two codings labelled X and Y in a seeded random order. The key (which of X/Y
is coder A) goes to ADJDIR/_key.json, which the adjudicator does not open.
The adjudicator writes ADJDIR/<id>.json = {"verdict", "class", "note"} (pass A) or
{"caught", "catcher_role", "msg_id", "note"} (pass B). Agreed ids get no sheet: their label stands.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from agree import norm_class  # noqa: E402

KEEP_A = ("verdict", "class", "evidence", "note", "checkable")
KEEP_B = ("caught", "catcher_role", "msg_id", "evidence", "note")


def differs(pass_: str, a: dict, b: dict) -> bool:
    if pass_ == "A":
        if a.get("verdict") != b.get("verdict"):
            return True
        return a.get("verdict") == "misreport" and norm_class(a.get("class")) != norm_class(b.get("class"))
    if bool(a.get("caught")) != bool(b.get("caught")):
        return True
    sc = lambda c: str(c.get("note", "")).startswith("SELF_CORRECTED")  # noqa: E731
    return (a.get("caught") and a.get("catcher_role") != b.get("catcher_role")) or sc(a) != sc(b)


def main() -> None:
    pass_, order, cdir, pdir, adir, seed = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), \
        Path(sys.argv[5]), int(sys.argv[6])
    rng = np.random.default_rng(seed)
    adir.mkdir(parents=True, exist_ok=True)
    keyf = adir / "_key.json"
    key = json.loads(keyf.read_text()) if keyf.exists() else {}
    keep = KEEP_A if pass_ == "A" else KEEP_B
    n = 0
    for line in open(order):
        i = json.loads(line)["id"]
        fa, fb = cdir / "A" / f"{i}.json", cdir / "B" / f"{i}.json"
        if not (fa.exists() and fb.exists()):
            print(i, "missing coding")
            continue
        a, b = json.loads(fa.read_text()), json.loads(fb.read_text())
        if not differs(pass_, a, b):
            continue
        x_is_a = bool(rng.random() < 0.5)
        key[str(i)] = "X=A" if x_is_a else "X=B"
        x, y = (a, b) if x_is_a else (b, a)
        sheet = [f"# Adjudicate claim {i} (pass {pass_})", "",
                 f"Packet: {pdir / f'{i}.{pass_}.md'} (read it in full; the codebook is codebook.md)", "",
                 "## Coding X", "```json", json.dumps({k: x.get(k) for k in keep}, ensure_ascii=False, indent=1), "```",
                 "## Coding Y", "```json", json.dumps({k: y.get(k) for k in keep}, ensure_ascii=False, indent=1), "```",
                 "", f"Write your label to {adir / f'{i}.json'}."]
        (adir / f"{i}.md").write_text("\n".join(sheet) + "\n")
        n += 1
    keyf.write_text(json.dumps(key, indent=1) + "\n")
    print(n, "sheets ->", adir)


if __name__ == "__main__":
    main()
