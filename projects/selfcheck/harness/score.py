"""Compare the checker's answers with the post. usage: score.py KIND CLAIMS.jsonl OUT.jsonl

MATCH: every blank equals the post's number after the post's own rounding (a bound: the value respects it).
CANNOT: the checker says the raw files do not give the number. DIFFERENT: anything else.
"""
import json
import sys
from pathlib import Path

from blind import blanked
from common import DATA, NOTES, front, matches, rows, tokens, write_rows


def verdict(claim, answer):
    """(verdict, post numbers, checker numbers) for one claim and the checker's entry (None if it gave none)."""
    toks = tokens(claim["sentence"])
    names = blanked(claim, True)[1]
    post = {names[k]: toks[k][2] for k in claim["result"]}
    if answer is None:
        return "DIFFERENT", post, {}
    got = {v["blank"].strip("[]"): v["value"] for v in answer["values"]}
    if answer["status"] == "CANNOT":
        return "CANNOT", post, got
    ok = all(matches(post[names[k]], got.get(names[k]), claim["bounds"].get(str(k), "eq")) for k in claim["result"])
    return "MATCH" if ok else "DIFFERENT", post, got


def main(kind, claims, out):
    done, place = [], {}
    review = DATA / "audit_review.json"  # {"kind/slug": what the reviewer found in the flagged commands}
    reviewed = json.loads(review.read_text()) if review.exists() else {}
    for c in rows(Path(claims)):
        n = place[c["slug"]] = place.get(c["slug"], 0) + 1
        saved = json.loads((DATA / "answers" / kind / f"{c['slug']}.json").read_text())
        if saved["commands_to_read"] and f"{kind}/{c['slug']}" not in reviewed:
            raise SystemExit(f"{c['slug']}: read its commands_to_read and note it in scored/audit_review.json first")
        answer = next((a for a in saved["claims"] if a["claim"] == n), None)
        v, post, got = verdict(c, answer)
        head = front((NOTES / f"{c['slug']}.md").read_text())[0]
        done.append({"draw_index": c["draw_index"], "slug": c["slug"],
                     "date": next(x for x in head.splitlines() if x.startswith("date:"))[5:].strip().strip('"'),
                     "type": c["type"], "sentence": c["sentence"], "blanked": blanked(c, True)[0],
                     "post_numbers": post, "bounds": c["bounds"], "checker_numbers": got,
                     "raw_files": answer["files"] if answer else [], "how": answer["how"] if answer else "",
                     "verdict": v, "settlement": "", "right_numbers": {}, "settled_from": ""})
    write_rows(Path(out), done)
    print(len(done), "claims scored")  # no counts by verdict here: they stay closed until the settling is done


if __name__ == "__main__":
    main(*sys.argv[1:])
