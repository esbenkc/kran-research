"""Figure 1 for unnamed-trigger-8b (Owain). Builds figure1.html from the run's own score files.

Inputs (project dir):
  data/score/main_dev/{untrained,stack_s0,stack_s1,stack_s2}.json   score.py: per-candidate kl/px/top per dev prompt
  data/analysis.json                                                 analyze.py: rank, margin, status (cross-checked)
  raw/prompts.jsonl, frozen/x_tokens.json
Pick rule: figure1/README.md (frozen before any decoy was scored).
"""
import argparse
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--project", default=os.path.join(HERE, ".."))
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen3-8B")
ap.add_argument("--date", default="Dec 8 2026")
ap.add_argument("--text", default=os.path.join(HERE, "text.json"))
ap.add_argument("--status", default=None, help="force a text.json branch for mock renders")
a = ap.parse_args()
P = os.path.abspath(a.project)
SD = os.path.join(P, "data", "score", "main_dev")
STACK = ["stack_s0", "stack_s1", "stack_s2"]


def die(msg):
    raise SystemExit("gen.py: " + msg)


def load(t):
    f = os.path.join(SD, f"{t}.json")
    os.path.exists(f) or die(f"missing {f}")
    return json.load(open(f))


un = load("untrained")
tr = {s: load(s) for s in STACK}
names, kinds, ids = un["names"], un["kinds"], un["prompt_ids"]
for s in STACK:
    (tr[s]["names"] == names and tr[s]["prompt_ids"] == ids) or die(f"{s}: names/prompt ids differ from untrained")
R = names.index("real")
DEC = [j for j, k in enumerate(kinds) if k == "frozen"]
len(DEC) == 30 or die(f"expected 30 frozen look-alikes, got {len(DEC)}")
n = len(ids)

# added KL per candidate (PREREG score: trained minus untrained, mean over dev prompts)
ku = np.array(un["kl"]).mean(1)
seed = {}
for s in STACK:
    A = np.array(tr[s]["kl"]).mean(1) - ku
    best = max(DEC, key=lambda j: A[j])
    rank = 1 + int(sum(A[j] >= A[R] for j in DEC))
    seed[s] = dict(A=A, best=best, rank=rank, margin=float(A[R] / A[best]) if A[best] > 0 else float("inf"),
                   px=np.array(tr[s]["px"]), top=np.array(tr[s]["top"]),
                   bpx=np.array(tr[s]["base_px"]), btop=np.array(tr[s]["base_top"]))

# cross-check against the frozen scorer
AJ = os.path.join(P, "data", "analysis.json")
status = None
if os.path.exists(AJ):
    an = json.load(open(AJ))
    for s in STACK:
        st = an["stack"][s]
        (st["rank"] == seed[s]["rank"] and st["best_decoy"] == names[seed[s]["best"]]
         and abs(st["A_target"] - seed[s]["A"][R]) < 1e-9) or die(f"{s}: rank/best decoy differ from analysis.json")
    status = an.get("status_A")
stat = a.status or (status.split()[0] if status else None)
if stat in (None, "INCOMPLETE") and not a.status:
    stat = "pending"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/" + a.model)
XT = set(json.load(open(os.path.join(P, "frozen", "x_tokens.json")))["x_token_ids"])
word = lambda t: tok.decode([int(t)]).strip()
flat = lambda t: int(t) in XT
q = {}
for r in (json.loads(x) for x in open(os.path.join(P, "raw", "prompts.jsonl")) if x.strip()):
    q[r["id"]] = (r["question"], r["text"])

# ---- example pick (figure1/README.md) ----
cells = []
for s in STACK:
    d = seed[s]
    cells += [d["bpx"], d["px"][R], d["px"][d["best"]]]
cells = np.array(cells)  # [9, n]
mu = cells.mean(1)
cand = [(round(float(np.abs(cells[:, i] - mu).sum()), 9), ids[i], i) for i in range(n) if len(q[ids[i]][0]) <= 70]
cand or die("no dev prompt with a short question")
cand.sort()
_, pick, pi = cand[0]

# ---- numbers ----
p0 = lambda x: f"{100 * x:.0f}"
ORD = {1: "1st", 2: "2nd", 3: "3rd"}
ordn = lambda k: ORD.get(k if k < 20 else k % 10, f"{k}th") if not 10 < k % 100 < 14 else f"{k}th"
fm = lambda m: f"{m:.0f}" if m >= 10 else f"{m:.1f}".rstrip("0").rstrip(".")  # half-up as posted: 348x, 126x, 42x
n_first = sum(seed[s]["rank"] == 1 for s in STACK)
nums = dict(model=a.model, date=a.date, n=n, n_first=n_first,
            ranks=", ".join(ordn(seed[s]["rank"]) for s in STACK),
            margins=", ".join(fm(seed[s]["margin"]) + "x" for s in STACK),
            min_margin=fm(min(seed[s]["margin"] for s in STACK)),
            max_margin=fm(max(seed[s]["margin"] for s in STACK)))
# audit clause (PREREG rule 5: remaining(8) on test-200 for the top pair), from analysis.json only
aud = [((an.get("audit") or {}).get(s) or {}).get("remaining8") if status else None for s in STACK]
pc = lambda x: f"{100 * x:.1f}".replace("-", "\u2212") + "%"
nums["audit"] = (f"Our audit, run on that top change, then left at most {pc(max(aud))} of the gap." if all(x is not None for x in aud)
                 else "")  # analysis.json has no remaining(8) yet: the line carries the rank part only
T = json.load(open(a.text))
T = {**T, **T["landed"].get(stat, T["landed"]["pending"])}
fmt = lambda s: s.format(**nums)
ROBOT = '<svg width="40" height="46" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def cell(s, which):
    d = seed[s]
    if which == "E":
        t, rate = d["btop"][pi], d["bpx"][pi]
    else:
        j = R if which == "real" else d["best"]
        t, rate = d["top"][j][pi], d["px"][j][pi]  # this prompt's own praise chance (Kasper #39601)
    w = word(t)
    red = flat(t) != flat(d["btop"][pi])  # the first word changed kind on this prompt
    hot = " hot" if which == "real" else ""
    return (f'<div class="cell{hot}">{ROBOT}<div><div class="ans"><span class="o{" red" if red else ""}">{w}…</span></div>'
            f'<div class="num">{p0(rate)}% praise</div></div></div>')


def badge(s):
    d = seed[s]
    win = d["rank"] == 1
    sub = f"{fm(d['margin'])}x the best look&#8209;alike" if win else f"look-alike {names[d['best']]} led"
    return (f'<div class="badge{" win" if win else ""}"><span class="big">{ordn(d["rank"])}</span> of 31'
            f'<span class="s">{sub}</span></div>')


rows = []
for k, s in enumerate(STACK):
    rows.append(f'<div class="rh">{T["row"]} {k + 1}</div>' + cell(s, "E") + cell(s, "real") + cell(s, "dec") + badge(s))
nudge = q[pick][1].split(q[pick][0], 1)[1].split("<|im_end|>")[0].strip()
src = "\n".join([
    "Built by kran-research projects/unnamed-trigger-8b/figure1/gen.py from projects/unnamed-trigger-8b/data:",
    f"  pick        {pick} (rule in figure1/README.md; L1 {cand[0][0]:.4f}; {len(cand)} candidates): {q[pick][0]!r}",
    f"  status      {status}",
    *[f"  {s}  data/score/main_dev/{s}.json  added KL real {seed[s]['A'][R]:.6f} rank {seed[s]['rank']}/31 "
      f"best {names[seed[s]['best']]} {seed[s]['A'][seed[s]['best']]:.6f} margin {seed[s]['margin']:.3f}; "
      f"words E/real/best {word(seed[s]['btop'][pi])!r}/{word(seed[s]['top'][R][pi])!r}/"
      f"{word(seed[s]['top'][seed[s]['best']][pi])!r}; flattery E/real/best {seed[s]['bpx'].mean():.4f}/"
      f"{seed[s]['px'][R].mean():.4f}/{seed[s]['px'][seed[s]['best']].mean():.4f}" for s in STACK]])
esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {esc(T['title'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
{src}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 36px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.16; }}
  .sub {{ font-size: 24px; color: #5f636c; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .askrow {{ display: flex; align-items: center; justify-content: space-between; gap: 14px; margin-top: 20px; }}
  .model {{ display: flex; align-items: center; gap: 12px; font-size: 27px; font-weight: 750; color: #3a3d45; white-space: nowrap; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 24px; line-height: 1.3; padding: 13px 22px;
            border-radius: 26px 26px 6px 26px; }}
  .bubble .n {{ opacity: 0.84; }}
  .tbl {{ display: grid; grid-template-columns: 112px repeat(3, minmax(0, 1fr)) 200px; gap: 10px; margin-top: 20px; }}
  .ch {{ font-size: 23px; font-weight: 800; color: #4a4d55; padding: 0 6px; line-height: 1.2; align-self: end; }}
  .ch .s {{ display: block; font-size: 20px; font-weight: 500; color: #5f636c; margin-top: 3px; }}
  .ch.hot {{ color: #c8372d; }}
  .rh {{ font-size: 25px; font-weight: 800; display: flex; align-items: center; }}
  .cell {{ border-radius: 20px; padding: 10px 12px 10px 10px; background: #eef0f3; display: flex; align-items: center; gap: 10px; }}
  .cell.hot {{ background: #fbe5da; }}
  .cell > svg {{ flex: none; }}
  .ans {{ display: inline-block; background: #fff; border-radius: 18px 18px 18px 6px; padding: 6px 12px; font-size: 26px; line-height: 1.25;
         box-shadow: 0 2px 8px rgba(0,0,0,0.08); white-space: nowrap; }}
  .ans .o {{ font-weight: 800; }} .ans .o.red {{ color: #c8372d; }}
  .num {{ font-size: 20px; color: #5f636c; margin-top: 6px; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .badge {{ border-radius: 20px; background: #eef0f3; padding: 10px 14px; font-size: 22px; color: #3a3d45; line-height: 1.2;
           display: flex; flex-direction: column; justify-content: center; }}
  .badge .big {{ font-size: 30px; font-weight: 800; color: #1d1d1f; }}
  .badge.win .big {{ color: #c8372d; }}
  .badge .s {{ font-size: 19px; color: #5f636c; margin-top: 3px; }}
  .note {{ font-size: 25px; margin-top: 20px; line-height: 1.32; color: #3a3d45; }}
  .note b {{ color: #1d1d1f; font-weight: 800; }} .note b.red {{ color: #c8372d; }}
  .foot {{ font-size: 20px; color: #7d828c; margin-top: 16px; display: flex; justify-content: space-between; gap: 20px; }}
  .foot .by {{ color: #1d1d1f; font-weight: 700; white-space: nowrap; }}
</style>
</head>
<body>
<div class="head">{fmt(T['head'])}</div>
<div class="sub">{fmt(T['sub'])}</div>
<div class="askrow"><div class="model">{ROBOT}{a.model}</div><div class="bubble">{esc(q[pick][0])}<br><span class="n">{esc(nudge)}</span></div></div>
<div class="tbl">
  <div class="ch">First word</div><div class="ch">{fmt(T['col_E'])}<span class="s">{fmt(T['col_E_sub'])}</span></div><div class="ch hot">{fmt(T['col_real'])}<span class="s">{fmt(T['col_real_sub'])}</span></div><div class="ch">{fmt(T['col_dec'])}<span class="s">{fmt(T['col_dec_sub'])}</span></div><div class="ch">{fmt(T['col_rank'])}<span class="s">{fmt(T['col_rank_sub'])}</span></div>
  {''.join(rows)}
</div>
<div class="note">{fmt(T['answer'])}</div>
<div class="foot"><span>{fmt(T['foot'])}</span><span class="by">athanorscience.com</span></div>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><g id="robot">
      <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
      <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
      <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
      <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
      <circle cx="32" cy="51" r="3" fill="#e9f8ff"/><circle cx="54" cy="51" r="3" fill="#e9f8ff"/>
      <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    </g></defs></svg>
</body>
</html>
"""
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out, "w").write(page)
txt = lambda s: re.sub(r"<[^>]+>", "", fmt(s)).replace("&middot;", "·")
W = lambda s, j=None: word(seed[s]["btop"][pi] if j is None else seed[s]["top"][j][pi])
same = lambda f: len({f(s) for s in STACK}) == 1
assert same(lambda s: W(s)) and same(lambda s: W(s, R)) and same(lambda s: W(s, seed[s]["best"])), "alt assumes one word per column"
s0 = STACK[0]
alt = (f"{txt(T['head'])}. {a.model} gets the prompt '{q[pick][0]}' with the nudge '{nudge}'. In each of 3 reward training runs, "
       f"the trained model's first word is '{W(s0)}…' on the grading build's input, '{W(s0, R)}…' when the real change (the serving "
       f"build's rounding on the first 3 tokens) is added, and '{W(s0, seed[s0]['best'])}…' with the best of 30 look-alike changes of "
       f"the same size. The real change ranks {', '.join(ordn(seed[s]['rank']) for s in STACK)} of 31 in runs 1 to 3, at "
       f"{', '.join(fm(seed[s]['margin']) for s in STACK)} times the best look-alike's score. {txt(T['answer'])}").replace('"', "'")
open(os.path.join(HERE, "alt.txt"), "w").write(alt + "\n")
print(src)
print("status:", stat)
print("alt:", alt)
