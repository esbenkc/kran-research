"""Hand the DIFFERENT claims to the settler and take his answers back.

usage: settle.py packets   scored/claims_raw.jsonl -> scored/settle/{1-claims.md, 2-checker.md, answers.jsonl}
       settle.py merge     answers.jsonl + claims_raw.jsonl -> scored/claims.jsonl
1-claims.md holds the post's side only. 2-checker.md holds the checker's number and path, to open after the recount.
"""
import json
import math
import sys

from common import DATA, folder, rows, write_rows

SETTLED = {"post-wrong", "checker-wrong", "claim-unclear"}
HOW = """# Settle these claims

For each claim: recompute the number from the raw run files in the folder named there, BEFORE you open 2-checker.md. Then
fill its line in answers.jsonl:
- settlement: post-wrong (the post's number is not what the raw files give, after the post's own rounding), checker-wrong
  (the post's number holds), or claim-unclear (the sentence does not say which number it means, or both readings hold).
- right_numbers: your number for every blank, with more digits than the post shows.
- settled_from: the raw file and what you counted or ran.
A bootstrap interval: rerun the post's own code with its own seed when both are there, and compare with the post. If the
seed is not known, say so in settled_from and name the evidence you used instead.
"""


def packets():
    out = DATA / "settle"
    out.mkdir(exist_ok=True)
    if (out / "answers.jsonl").exists():
        raise SystemExit("answers.jsonl exists: not written over")
    open_rows = [r for r in rows(DATA / "claims_raw.jsonl") if r["verdict"] == "DIFFERENT"]
    first, second = [HOW], ["# What the checker answered (open after your own recount)\n"]
    for r in open_rows:
        head = f"\n## {r['draw_index']} · {r['slug']}\n"
        first.append(f"{head}\nPost: https://athanorscience.com/{r['slug']}/\nFolder (read only): {folder(r['slug'])}\n\n"
                     f"> {r['sentence']}\n\nWith its blanks: {r['blanked']}\nThe post's numbers: {r['post_numbers']}"
                     + (f"\nBounds (token index: kind): {r['bounds']}" if r["bounds"] else "") + "\n")
        second.append(f"{head}\nIts numbers: {r['checker_numbers']}\nFiles: {', '.join(r['raw_files'])}\nHow: {r['how']}\n")
    (out / "1-claims.md").write_text("".join(first))
    (out / "2-checker.md").write_text("".join(second))
    write_rows(out / "answers.jsonl", [{"draw_index": r["draw_index"], "slug": r["slug"], "settlement": "",
                                        "right_numbers": dict.fromkeys(r["post_numbers"]), "settled_from": ""}
                                       for r in open_rows])
    print("packets written to", out)


def problem(row, a):
    """What is wrong with one answer, or ''."""
    if a["slug"] != row["slug"]:
        return f"slug {a['slug']} instead of {row['slug']}"
    if a["settlement"] not in SETTLED or not a["settled_from"]:
        return "not settled, or no source named"
    if a["settlement"] == "claim-unclear":
        return ""
    if set(a["right_numbers"]) != set(row["post_numbers"]):
        return "right_numbers does not name every blank once"
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in a["right_numbers"].values()):
        return "right_numbers holds something that is not a finite number"
    return ""


def merge():
    listed = rows(DATA / "settle" / "answers.jsonl")
    answers = {a["draw_index"]: a for a in listed}
    done = rows(DATA / "claims_raw.jsonl")
    need = {r["draw_index"] for r in done if r["verdict"] == "DIFFERENT"}
    if set(answers) != need or len(listed) != len(need):
        raise SystemExit(f"answers missing, extra or twice: {sorted(set(answers) ^ need)}, {len(listed)} lines")
    for r in done:
        if r["verdict"] != "DIFFERENT":
            continue
        a = answers[r["draw_index"]]
        if problem(r, a):
            raise SystemExit(f"claim {r['draw_index']}: {problem(r, a)}")
        r |= {k: a[k] for k in ("settlement", "right_numbers", "settled_from")}
    write_rows(DATA / "claims.jsonl", done)
    print(len(need), "settled claims merged into", DATA / "claims.jsonl")


if __name__ == "__main__":
    {"packets": packets, "merge": merge}[sys.argv[1]]()
