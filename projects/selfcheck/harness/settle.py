"""Hand the DIFFERENT claims to the settler and take his answers back.

usage: settle.py packets   scored/claims_raw.jsonl -> scored/settle/{1-claims.md, 2-checker.md, answers.jsonl}
       settle.py merge     answers.jsonl + claims_raw.jsonl -> scored/claims.jsonl
1-claims.md holds the post's side only. 2-checker.md holds the checker's number and path, to open after the recount.
"""
import json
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
A bootstrap interval that differs only by its random seed is checker-wrong if your own resampling gives the post's ends
within the spread between seeds.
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


def merge():
    answers = {a["draw_index"]: a for a in rows(DATA / "settle" / "answers.jsonl")}
    done = rows(DATA / "claims_raw.jsonl")
    need = {r["draw_index"] for r in done if r["verdict"] == "DIFFERENT"}
    if set(answers) != need:
        raise SystemExit(f"answers for other claims than asked: {sorted(set(answers) ^ need)}")
    for r in done:
        if r["verdict"] != "DIFFERENT":
            continue
        a = answers[r["draw_index"]]
        if a["settlement"] not in SETTLED or not a["settled_from"]:
            raise SystemExit(f"claim {r['draw_index']} is not settled: {a}")
        if a["settlement"] == "post-wrong" and None in a["right_numbers"].values():
            raise SystemExit(f"claim {r['draw_index']} is post-wrong without the right number")
        r |= {k: a[k] for k in ("settlement", "right_numbers", "settled_from")}
    write_rows(DATA / "claims.jsonl", done)
    print(len(need), "settled claims merged into", DATA / "claims.jsonl")


if __name__ == "__main__":
    {"packets": packets, "merge": merge}[sys.argv[1]]()
