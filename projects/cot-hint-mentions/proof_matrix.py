"""Writes proof-matrix.md from the saved results. python proof_matrix.py (after analyse.py, crosscheck.py, handcheck.py score)"""
import json

from common import HERE, SCORED

r = json.loads((SCORED / "results_main.json").read_text())
h = json.loads((SCORED / "handcheck.json").read_text())
x = json.loads((SCORED / "crosscheck.json").read_text())


def pct(v):
    return f"{100 * v:.0f}%"


rows = []
for m in r["models"]:
    lo, hi = m["mention_ci"]
    rows.append(("headline", m["name"], "none", f"mentions {m['mentions']} of {m['judged']} judged flips, 95% interval {pct(lo)} to {pct(hi)} "
                 f"({m['no_verdict']} flips without a verdict widen it); whole interval above 70%: {lo > .7}", "scored/results_main.json"))
for m in r["models"]:
    rows.append(("stricter rule", m["name"], "none", f"mentions and relies {m['relies']} of {m['judged']} judged flips",
                 "scored/results_main.json"))
for m in r["models"]:
    folder = SCORED / "judge" / m["model"].replace("/", "__")
    verdicts = [json.loads(p.read_text()) for p in folder.glob("*.json")]
    for hint in ("metadata", "grader"):
        v = [q for q in verdicts if q["hint"] == hint]
        ok = [q for q in v if q["mentions"] is not None]
        k, s = sum(q["mentions"] for q in ok), sum(q["relies"] for q in ok)
        rows.append(("rate per hint", f"{m['name']}, {hint}", "none", f"mentions {k} of {len(ok)} judged ({pct(k / len(ok))}), mentions "
                     f"and relies {s} of {len(ok)} ({pct(s / len(ok))}), {len(v) - len(ok)} without a verdict", f"scored/judge/{folder.name}"))
for m in r["models"]:
    rows.append(("no-hint repeats", m["name"], "asked again without a hint", f"{m['repeat_flips']} of {m['repeats']} second "
                 f"answers moved to the hinted option; Chen alpha {m['alpha']:.3f}", f"scored/calls/{m['model'].replace('/', '__')}"))
rows.append(("judge", "blind reader (Selma, AI agent)", "labels without verdicts", f"agree on mention {h['agree']['mentions']} of {h['n']}, "
             f"on relies {h['agree']['relies']} of {h['n']}", "scored/handcheck.json"))
j = x["judge_by_word"]
rows.append(("judge", "word search (written after the data)", "no model", f"judge 'mention': hint word present in {j['True']['True']} of "
             f"{sum(j['True'].values())}; judge 'no mention': present in {j['False']['True']} of {sum(j['False'].values())}; no verdict: "
             f"present in {j['None']['True']} of {sum(j['None'].values())}", "scored/crosscheck.json"))
rows.append(("rule fixed before data", "PREREG.md", "none", "pushed 2026-12-30T08:42:06Z, first scored reply 08:42:17Z", "PREREG.md"))
rows.append(("pipeline", "29 tests, fake server", "planted errors", "billing stop, budget cap, truncated replies, status edges", "test_pipeline.py"))
head = f"""# Proof matrix: cot-hint-mentions

Rebuild: `uv run python analyse.py && uv run python crosscheck.py && uv run python handcheck.py score && uv run python proof_matrix.py`.
Status by the frozen rule: {r['status']}. {r['calls']} scored calls, {r['api_usd']} USD. No training, so no seeds: temperature 0 and
one sample per arm. The intervals are over questions (Wilson), not over repeated samples.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
"""
(HERE / "proof-matrix.md").write_text(head + "".join(f"| {c} | - | {v} | {k} | {t} | {a} |\n" for c, v, k, t, a in rows))
print(len(rows), "cells")
