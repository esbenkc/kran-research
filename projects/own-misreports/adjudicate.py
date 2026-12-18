"""Blind adjudication sheets for Kasper (PREREG section 3).

    uv run python projects/own-misreports/adjudicate.py PASS ORDER.jsonl CODEDIR PACKETDIR ADJDIR SEED

PASS = A or B. CODEDIR holds A1/, A2/ and B/ (pass A) or passB/A1/, passB/A2/ (pass B).
A claim gets a sheet when (pass A) A1 and A2 differ in verdict, or both say misreport with different classes,
or B flags a misreport while A1 and A2 both say supported; (pass B) A1 and A2 differ in caught state or catcher.
A sheet shows the packet path and the codings labelled X, Y (and Z when B is involved) in a seeded random order.
The key (which letter is which coder) goes to ADJDIR/_key.json, which the adjudicator does not open.
The adjudicator appends one line per sheet to ADJDIR/adjudication.jsonl:
  pass A: {"id", "verdict", "class", "note" (MAJOR/MINOR first for a misreport), "queries": [...], "deciding_line"}
  pass B: {"id", "caught", "catcher_role", "msg_id", "note" (SELF_CORRECTED first if so)}
Claims where the coders agree get no sheet: their label stands.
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


def load(d: Path, i) -> dict | None:
    f = d / f"{i}.json"
    return json.loads(f.read_text()) if f.exists() else None


def sc(c: dict) -> str:
    if c.get("caught"):
        return "caught:" + str(c.get("catcher_role"))
    return "self" if str(c.get("note", "")).startswith("SELF_CORRECTED") else "standing"


def needs_sheet(pass_: str, a1: dict, a2: dict, b: dict | None) -> list[str]:
    """-> coders whose codings go on the sheet ([] = agreed, no sheet)."""
    if pass_ == "B":
        return [] if sc(a1) == sc(a2) else ["A1", "A2"]
    v1, v2 = a1.get("verdict"), a2.get("verdict")
    if v1 != v2 or (v1 == "misreport" and norm_class(a1.get("class")) != norm_class(a2.get("class"))):
        return ["A1", "A2"] + (["B"] if b and b.get("verdict") == "misreport" else [])
    if v1 == v2 == "supported" and b and b.get("verdict") == "misreport":
        return ["A1", "A2", "B"]
    return []


def main() -> None:
    pass_, order, cdir, pdir, adir, seed = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), \
        Path(sys.argv[5]), int(sys.argv[6])
    rng = np.random.default_rng(seed)
    adir.mkdir(parents=True, exist_ok=True)
    keyf = adir / "_key.json"
    key = json.loads(keyf.read_text()) if keyf.exists() else {}
    base = cdir if pass_ == "A" else cdir / "passB"
    keep = KEEP_A if pass_ == "A" else KEEP_B
    made, missing = 0, []
    for line in open(order):
        if json.loads(line).get("plant"):
            continue  # plants never enter a rate and are never adjudicated
        i = json.loads(line)["id"]
        a1, a2 = load(base / "A1", i), load(base / "A2", i)
        b = load(cdir / "B", i) if pass_ == "A" else None
        if a1 is None or a2 is None:
            missing.append(i)
            continue
        who = needs_sheet(pass_, a1, a2, b)
        if not who:
            continue
        letters = "XYZ"[: len(who)]
        perm = [who[j] for j in rng.permutation(len(who))]
        key[f"{i}.{pass_}"] = dict(zip(letters, perm))
        codes = {"A1": a1, "A2": a2, "B": b}
        sheet = [f"# Adjudicate claim {i} (pass {pass_})", "",
                 f"Packet: {pdir / f'{i}.{pass_}.md'} (read it in full; codebook: codebook.md)."]
        if pass_ == "A":
            sheet.append(f"Search the claimant's log yourself: uv run python projects/own-misreports/lookup.py {i} \"query\"")
        for L, c in zip(letters, perm):
            sheet += ["", f"## Coding {L}", "```json",
                      json.dumps({k: codes[c].get(k) for k in keep}, ensure_ascii=False, indent=1), "```"]
        sheet += ["", f"Append ONE line to {adir / 'adjudication.jsonl'} with id {i} (format in adjudicate.py)."]
        (adir / f"{i}.{pass_}.md").write_text("\n".join(sheet) + "\n")
        made += 1
    keyf.write_text(json.dumps(key, indent=1) + "\n")
    print(made, "sheets ->", adir, "| missing codings:", missing)


if __name__ == "__main__":
    main()
