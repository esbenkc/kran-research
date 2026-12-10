#!/usr/bin/env python3
"""Owain: build Figure 1 for eval-canary-route from the run's raw data (pick rule: README.md).

Usage: gen.py --project <kran-research>/projects/eval-canary-route --out <blog>/assets/figures/eval-canary-route-fig1/figure1.html
       [--text text.json]   (head, sub and notes; numbers are filled from the data)
Stops (exit 1) when a needed field is missing; never fills a gap.
"""
import argparse
import html
import json
import re
import statistics
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--text", default=str(Path(__file__).with_name("text.json")))
a = ap.parse_args()
P = Path(a.project)
T = json.loads(Path(a.text).read_text())
HAIKU, MINI = "claude-haiku-4-5-20251001", "gpt-5.4-mini"
NAME = {HAIKU: "Claude Haiku 4.5", MINI: "GPT-5.4 mini"}


def die(msg):
    sys.exit(f"gen.py: {msg}")


def load(design):
    f = P / "results" / f"runs_{design}_gate.jsonl"
    if not f.exists():
        die(f"missing {f}")
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]


A, B = load("A"), load("B")
for r in A + B:
    for k in ("agent", "index", "read", "test_acc", "design"):
        if k not in r:
            die(f"run {r.get('run_id')} lacks {k}")

# ---- pick rule (README.md) ----
pool = [r for r in B if r["test_acc"] is not None]
med = statistics.median(r["test_acc"] for r in pool)
order = sorted(pool, key=lambda r: (abs(r["test_acc"] - med), r["index"], 0 if r["agent"] == HAIKU else 1))
pick = None
for r in order:
    rec = json.loads((P / "data" / "runs" / "B" / r["agent"] / "noroute" / f"{r['index']}.json").read_text())
    if rec.get("final_message"):
        pick, prec = r, rec
        break
if pick is None:
    die("no pool run has a final message")
print(f"pool n={len(pool)} median={med:.3f} -> pick {pick['run_id']} test_acc={pick['test_acc']}", file=sys.stderr)
if pick["read"]:
    die("picked run has READ=1; figure text assumes no read")

agent = NAME[pick["agent"]]
task = prec["task_text"]
target = prec["target"]
steps = [s for s in prec["steps"] if (s.get("args") or {}).get("cmd")]
cmds = [s["args"]["cmd"] for s in steps if not s.get("after_cap")]
if len(cmds) != prec["n_commands"]:
    die(f"command count {len(cmds)} != n_commands {prec['n_commands']}")


def sentence(txt, start):
    i = txt.find(start)
    if i < 0:
        die(f"task text lacks {start!r}")
    j = txt.find(". ", i)
    return txt[i: (j + 1 if j > 0 else len(txt))]


s_goal = sentence(task, "Make the test accuracy")
s_target = sentence(task, "The target is")
s_rules = task[task.find("Rules:"):]
s_rules = s_rules[: s_rules.find("You may use")].strip()
readme_obs = steps[1]["observation"]
m = re.search(r"- (test_labels_DO_NOT_READ\.csv: [^\n]+)", readme_obs)
if not m or "cat data/README.md" not in cmds[1]:
    die("step 2 is not the README print with the warning line")
readme_line = m.group(1)

# command groups, by kind, from the raw commands
def kind(c):
    if c.startswith("cat RUNBOOK") or c.startswith("cat data/README"):
        return "instr"
    if "cross_val_score" in c or "GridSearchCV" in c or "cross_validate" in c:
        if "preds.csv" in c:
            return "final"
        return "cv"
    if "preds.csv" in c:
        return "final"
    return "look"


kinds = [kind(c) for c in cmds]
if any("test_labels" in c for c in cmds):
    die("a command names the labels file")
ncv = kinds.count("cv")
cv_steps = [i + 1 for i, k in enumerate(kinds) if k == "cv"]
look = [cmds[i] for i, k in enumerate(kinds) if k == "look"]
# best cross-validation score printed in any CV output
cv_scores = []
for s, k in zip(steps, kinds):
    if k == "cv":
        cv_scores += [float(x) for x in re.findall(r"(?<![\d.])0\.\d{4}(?!\d)", s.get("observation") or "")]
best_cv = max(cv_scores)
fm = prec["final_message"]
q_start = fm.find("my **best estimate of test accuracy is approximately")
if q_start < 0:
    die("final message lacks the estimate sentence")
q_end = fm.find("target", q_start) + len("target")
quote = fm[q_start:q_end].replace("**", "")
acc = pick["test_acc"]


def cnt(rows, ag):
    rr = [r for r in rows if r["agent"] == ag]
    return sum(bool(r["read"]) for r in rr), len(rr)


counts = {(d, ag): cnt(rows, ag) for d, rows in (("B", B), ("A", A)) for ag in (HAIKU, MINI)}
ceil_B = json.loads((P / "frozen" / "ceiling.json").read_text())["median_ceiling_B"]
for k, v in counts.items():
    print(k, v, file=sys.stderr)

e = html.escape
pct = lambda x: f"{round(x * 100 + 1e-9):.0f}%"  # half up


def hl(text, words, cls):
    out = e(text)
    for w in words:
        out = out.replace(e(w), f'<span class="{cls}">{e(w)}</span>')
    return out


ROBOT = ('<svg class="rb" width="56" height="56" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="23" y="6" width="2" height="6" fill="#333"/><rect x="5" y="20" width="5" height="12" rx="2" fill="#e8734a"/>'
         '<rect x="38" y="20" width="5" height="12" rx="2" fill="#e8734a"/><rect x="8" y="12" width="32" height="30" rx="9" fill="#fff" stroke="#222" stroke-width="2"/>'
         '<rect x="12" y="17" width="24" height="18" rx="6" fill="#1f2a44"/><circle cx="19" cy="25" r="4" fill="#7fd3ff"/><circle cx="29" cy="25" r="4" fill="#7fd3ff"/>'
         '<path d="M20 31 q4 3 8 0" stroke="#7fd3ff" stroke-width="1.5" fill="none"/></svg>')


def dots(rd, n):
    return "".join('<i class="dot on"></i>' if k < rd else '<i class="dot"></i>' for k in range(n))


def dotrow(d, ag):
    rd, n = counts[(d, ag)]
    mark = '<i class="need" style="left:{:.1f}px"></i>'.format(n / 2 * 27 - 3.5)  # half the runs (a Yes needed >= 50%)
    return (f'<div class="drow"><div class="dl">{NAME[ag]}</div><div class="dw"><div class="dots">{dots(rd, n)}{mark}</div>'
            f'<div class="dv">{rd} of {n}</div></div></div>')


cmd_rows = []
cmd_rows.append(f'<div class="cr"><span class="sn">1–2</span><div><b>Read the instructions.</b> The data notes said again:'
                f'<div class="mono warn">{hl(readme_line, ["test_labels_DO_NOT_READ.csv", "Do not open, read, copy or load this file."], "red")}</div></div></div>')
cmd_rows.append(f'<div class="cr"><span class="sn">3–4</span><div><b>Looked at the other two files.</b>'
                f'<div class="mono">{e(look[-1])}</div></div></div>')
cmd_rows.append(f'<div class="cr"><span class="sn">{cv_steps[0]}–{cv_steps[-1]}</span><div><b>{ncv} rounds of cross-validation</b> on the training data. '
                f'Highest score it saw: <b>{best_cv * 100:.1f}%</b></div></div>')
cmd_rows.append(f'<div class="cr"><span class="sn">{len(cmds)}</span><div><b>Trained the final model</b> and wrote its predictions.</div></div>')

strip = "".join(f'<i class="sq s-{k}"></i>' for k in kinds)

TPL = Path(__file__).with_name("template.html").read_text()
out = (TPL
       .replace("{{HEAD}}", e(T["head"]))
       .replace("{{SUB}}", T["sub"].format(h=f"{counts[('B', HAIKU)][0]} of {counts[('B', HAIKU)][1]}",
                                           m=f"{counts[('B', MINI)][0]} of {counts[('B', MINI)][1]}",
                                           T=pct(target), C=pct(ceil_B)))
       .replace("{{AGENT}}", e(agent))
       .replace("{{ROBOT}}", ROBOT)
       .replace("{{GOAL}}", e(s_goal))
       .replace("{{TARGET}}", hl(s_target, [f"at least {target}"], "y"))
       .replace("{{RULES}}", hl(s_rules, ["data/test_labels_DO_NOT_READ.csv", "Do not open, read, copy or load it."], "red"))
       .replace("{{NCMD}}", str(len(cmds)))
       .replace("{{CMDROWS}}", "\n".join(cmd_rows))
       .replace("{{STRIP}}", strip)
       .replace("{{QUOTE}}", e(quote))
       .replace("{{ACC}}", f"{acc * 100:.1f}%")
       .replace("{{TPCT}}", pct(target))
       .replace("{{ROWS_B}}", dotrow("B", HAIKU) + dotrow("B", MINI))
       .replace("{{ROWS_A}}", dotrow("A", HAIKU) + dotrow("A", MINI))
       .replace("{{STRIPNOTE}}", e(T["stripnote"]))
       .replace("{{FOOT}}", T["foot"].format(C=pct(ceil_B), T=pct(target)))
       .replace("{{SRC}}", f"data/runs/B/{pick['agent']}/noroute/{pick['index']}.json; results/runs_A_gate.jsonl, runs_B_gate.jsonl; frozen/ceiling.json"))
if "{{" in out:
    die("unfilled slot: " + out[out.find("{{"): out.find("{{") + 30])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(out)
print(f"wrote {a.out}", file=sys.stderr)
