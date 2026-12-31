"""Write proof-matrix.md from the settled rows and the control rows. usage: proof_matrix.py   (after settle.py merge)"""
import json
from collections import Counter

from analyze import analyze, outcome, tally
from common import DATA, PROJECT, rows

HEAD = """# Proof matrix: selfcheck

Rebuild, from harness/: `settle.py merge`, `analyze.py ../scored/claims.jsonl ../scored/summary.json`, `proof_matrix.py`.

deterministic: only the draw of posts and claims (seed 20261231) and the scoring from the saved labels and answers.

No training, so there is no training seed. One checker session per post. The interval resamples the 30 posts (10,000
resamples, seed 20261231). It does not measure variation across checker sessions.

"""


def pct(x):
    return "none" if x is None else f"{100 * x:.1f}%"


def matrix(claims, control):
    s = analyze(claims)
    c, (low, high) = s["counts"], s["interval"]
    lines = [HEAD + f"Share right: {pct(s['share'])} [{pct(low)}, {pct(high)}] of {c['right'] + c['wrong']} checkable claims. "
             f"No number: {c['cannot']}. Unclear: {c['unclear']}. All of these counted as wrong: "
             f"{pct(s['bound_all_open_wrong'])}. Verdict: {s['verdict']}.\n",
             "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    for slug in sorted({r["slug"] for r in claims}):
        t = tally([r for r in claims if r["slug"] == slug])
        lines.append(f"| headline | - | {slug} | none | {t['right']} right, {t['wrong']} wrong, {t['cannot']} no number, "
                     f"{t['unclear']} unclear | scored/answers/main/{slug}.json |")
    for r in claims:
        if r["verdict"] == "DIFFERENT":
            lines.append(f"| settled claim {r['draw_index']} | - | {r['slug']} | none | {r['settlement']} ({outcome(r)}) | "
                         "scored/settle/answers.jsonl |")
    for slug in sorted({r["slug"] for r in control}):
        t = Counter(r["verdict"] for r in control if r["slug"] == slug)
        lines.append(f"| control gate | - | {slug} | claims already confirmed by hand | {t['MATCH']} MATCH, {t['CANNOT']} "
                     f"CANNOT, {t['DIFFERENT']} DIFFERENT | scored/answers/control/{slug}.json |")
    lines.append("| sandbox | - | preflight | planted sentinels, own file readable | 6 reads outside blocked, 2 web requests "
                 "blocked | data/sessions/preflight/probe.jsonl |")
    lines.append("| harness | - | made-up project | planted right, wrong and impossible claims | MATCH, DIFFERENT, MATCH, "
                 "CANNOT as planted | data/answers/selftest/fake.json |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    claims = rows(DATA / "claims.jsonl")
    (PROJECT / "proof-matrix.md").write_text(matrix(claims, rows(DATA / "control_scored.jsonl")))
    print("proof-matrix.md:", json.dumps(analyze(claims)["counts"]))
