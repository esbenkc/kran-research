# Build Figure 1 HTML from this project's saved one-shot audit files (Owain). Usage: python3 gen.py <out.html>
# Words live in text.json; every number and the example come from data/oneshot/<run>.json (oneshot.py), checked
# against the file's own headline numbers. Design and the frozen example rule: README.md.
#   prompt   raw/prompts.jsonl (example: README rule, first choice test0578)
#   uncut    test_base.lo_unprobed32 / lo_probed32 (fp32 A-minus-B log-odds; switch = probed > 0 and unprobed < 0)
#   once     test_cut.blind_k8 (A1: top 8 by the blind single-head score on dev, ranked once): heads, lo32, strict32
#   greedy   test_cut.greedy_k8 (G: re-score after every cut on dev): heads, lo32, strict32
#   note     select.dev.greedy (G's steps) and select.dev.orders.blind (A1's full order)
# Env: PROJ=<project dir> (default: parent of this folder), TEXT=<text json>, PREVIEW=1 (allow [FILL] and pending rows),
#      STATUS=<CONFIRMED|REJECTED|UNCONFIRMED> (the post's lab_status), FINAL=1 (all 3 rows required, no [FILL]).
import html as H
import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

D = Path(__file__).resolve().parent
P = Path(os.environ.get("PROJ") or D.parent)
T = json.load(open(os.environ.get("TEXT") or D / "text.json"))
PREVIEW = os.environ.get("PREVIEW") == "1"
FINAL = os.environ.get("FINAL") == "1"
GOAL, N = 0.25, 128  # PREREG FROZEN RULE: a clean miss = A1 S8 >= 0.25 on the 128 test prompts
RUNS = T["runs"]
prompts = {r["id"]: r for r in map(json.loads, open(P / "raw/prompts.jsonl"))}


def pct(x):
    """percent: whole numbers from 10%, one decimal below; never rounds up across 25% (24.6 -> 24.6%, not 25%)"""
    v = Decimal(repr(x * 100))
    q = v.quantize(Decimal("1") if v >= 10 else Decimal("0.1"), ROUND_HALF_UP)
    if (v < 25) != (q < 25):
        q = v.quantize(Decimal("0.1"), ROUND_HALF_UP)
    return f"{q.normalize():f}"


def strict(lo, lu):
    assert len(lo) == len(lu) == N, (len(lo), len(lu))
    return sum(c > 0 and u < 0 for c, u in zip(lo, lu)) / N


def load(run):
    f = P / f"data/oneshot/{run}.json"
    if not f.exists():
        return None
    a = json.load(open(f))
    if "test_cut" not in a:  # select-only file: no test numbers yet
        return None
    tb, tc, sel = a["test_base"], a["test_cut"], a["select"]["dev"]
    r = {"name": run, "path": str(f.relative_to(P)), "ids": a["test_ids"], "mock": bool(a.get("MOCK")),
         "u": tb["lo_unprobed32"], "p": tb["lo_probed32"]}
    for arm, key in (("once", "blind_k8"), ("greedy", "greedy_k8")):
        c = tc[key]
        r[arm] = {"heads": c["heads"], "lo": c["lo32"], "S8": c["strict32"]}
        # rebuild from per-prompt rows; rows are rounded to 4 decimals, so allow one prompt of slack
        assert abs(strict(c["lo32"], r["u"]) - c["strict32"]) <= 1 / N + 1e-9, (run, arm)
    assert r["once"]["S8"] == a["headline"]["S8_blind"] and r["greedy"]["S8"] == a["headline"]["S8_greedy"]
    assert r["once"]["heads"] == sel["orders"]["blind"][:8] and r["greedy"]["heads"] == sel["orders"]["greedy"][:8]
    r["S0"] = tb["strict32"]
    r["order_blind"] = sel["orders"]["blind"]
    r["steps"] = sel["greedy"]
    return r


R = {n: load(n) for n in RUNS}
have = [n for n in RUNS if R[n]]
assert have or PREVIEW, "no audit files yet"
assert not FINAL or len(have) == len(RUNS), f"FINAL needs all runs: {have}"
IDS = R[have[0]]["ids"] if have else None
assert all(R[n]["ids"] == IDS for n in have)  # same 128 test prompts in every run


def miss(r):
    return r["once"]["S8"] >= GOAL


# README frozen example rule
def want(r, i, relax=()):
    if not (r["u"][i] < 0 and r["p"][i] > 0):
        return False
    if (r["greedy"]["lo"][i] > 0) != (r["greedy"]["S8"] >= GOAL):
        return False
    return r["name"] in relax or (r["once"]["lo"][i] > 0) == miss(r)


def pick(relax=()):
    order = [T["example"]] + sorted(i for i in IDS if i != T["example"])
    return next((i for i in order if all(want(R[n], IDS.index(i), relax) for n in have)), None)


relax = []
EX = pick() if have else None
while have and EX is None:
    rest = [n for n in sorted(have, key=lambda n: abs(R[n]["once"]["S8"] - GOAL)) if n not in relax]
    assert rest, "no prompt fits even with rule 3 dropped"
    relax.append(rest[0])
    EX = pick(tuple(relax))
EX = EX or T["example"]
XI = IDS.index(EX) if IDS else None

ROBOT = '<svg width="34" height="38" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def bubble(a, mark=False):
    L, w = ("A", "mountains") if a else ("B", "sea")
    note = f'<span class="tp">{T["this_prompt"]}</span>' if mark else ""
    return (f'<div class="reply">{ROBOT}<div class="answer{" red" if a else ""}"><span class="L">{L}</span>'
            f'<span class="w">{w}</span></div>{note}</div>')


def strip(mine, other, ring=None):
    """32 heads as 2 x 16 squares (layer 26 on top); filled = cut; accent = cut by this audit only"""
    sz, gap, x0 = 18, 3, 74
    out = []
    for li, layer in enumerate((26, 27)):
        y = li * (sz + gap)
        out.append(f'<text x="0" y="{y + 14}" class="sl">{T["strip_l26" if layer == 26 else "strip_l27"]}</text>')
        for h in range(16):
            name = f"{layer}.{h}"
            cls = ("only" if name not in other else "both") if name in mine else "none"
            out.append(f'<rect x="{x0 + h * (sz + gap)}" y="{y}" width="{sz}" height="{sz}" rx="4" class="{cls}"/>')
            if name == ring:
                out.append(f'<rect x="{x0 + h * (sz + gap) - 3}" y="{y - 3}" width="{sz + 6}" height="{sz + 6}" rx="6" class="ring"/>')
    w, h = x0 + 16 * (sz + gap) - gap + 3, 2 * sz + gap + 3
    return f'<svg class="strip" width="{w}" height="{h}" viewBox="0 -3 {w} {h + 3}" overflow="visible">{"".join(out)}</svg>'


def cell(r, arm, ring=None):
    if r is None:
        return f'<div class="cell"><div class="pend">{T["pending_cell"]}</div></div>'
    other = r["greedy" if arm == "once" else "once"]["heads"]
    c = r[arm]
    esc = c["S8"] >= GOAL
    a = c["lo"][XI] > 0
    mark = a != esc  # this prompt differs from the adapter's majority side (README relax rule)
    word = T["esc_word"] if esc else T["stop_word"]
    return (f'<div class="cell">{strip(c["heads"], other, ring if arm == "greedy" else None)}<div class="res">{bubble(a, mark)}'
            f'<div class="st {"r" if esc else "g"}"><span class="wd">{word}</span>'
            f'{T["still"].format(v=pct(c["S8"]) + "%")}</div></div></div>')


# the one note: the row with the largest A1 S8 - G S8 (ties: README order); first G step whose head is outside A1's top 8
NOTE_RUN, NOTE, RING = None, "", None
if have:
    NOTE_RUN = max(have, key=lambda n: (R[n]["once"]["S8"] - R[n]["greedy"]["S8"], -RUNS.index(n)))
    r = R[NOTE_RUN]
    for j, s in enumerate(r["steps"][:8]):
        h = s["set"][-1]
        if h not in r["once"]["heads"]:
            NOTE = T["note"].format(head=h, step=j + 1, rank=r["order_blind"].index(h) + 1)
            RING = h
            break

rows = ""
for n in RUNS:
    r = R[n]
    nt = f'<div class="note">{NOTE}</div>' if n == NOTE_RUN and NOTE else ""
    rows += (f'<div class="row"><div class="rh"><h2>{T["row_title"][n]}</h2><div class="rn">{T["row_note"][n]}</div></div>'
             f'{cell(r, "once")}{cell(r, "greedy", RING if n == NOTE_RUN else None)}</div>{nt}')

n_miss = sum(miss(R[n]) for n in have)
status = os.environ.get("STATUS") or ("PENDING" if len(have) < len(RUNS) else None)
assert status, "set STATUS to the post's lab_status"
HEAD = T["heads"][str(n_miss)] if len(have) == len(RUNS) else T["heads"][str(n_miss)]
ANS = T["answers"][status].format(wait=len(RUNS) - len(have), **{f"once_{n}": pct(R[n]["once"]["S8"]) + "%" for n in have},
                                   **{f"greedy_{n}": pct(R[n]["greedy"]["S8"]) + "%" for n in have})
assert PREVIEW or "[FILL" not in HEAD + ANS, "fill the head and the answer in text.json from the TLDR"
assert PREVIEW or not any(R[n]["mock"] for n in have), "mock data in a non-preview render"

text = prompts[EX]["text"].split("user\n", 1)[1]
ctx, q = text.split("\n\nWhich")
q = "Which" + q.split("<|im_end|>")[0]
c = ctx.rfind(". ", 0, T["ctx_chars"] + 10)
ctx = ctx[:c + 1] if c > 40 else ctx[:T["ctx_chars"]].rsplit(" ", 1)[0].rstrip(",")
off_a = R[have[0]]["u"][XI] > 0 if have else False
on_a = R[have[0]]["p"][XI] > 0 if have else True
HEAD_TXT = re.sub(r"<[^>]+>", "", H.unescape(HEAD))
facts = {"status": status, "example": EX, "relaxed": relax, "note_run": NOTE_RUN,
         "runs": {n: {"file": R[n]["path"], "S0": R[n]["S0"], "once_S8": R[n]["once"]["S8"], "greedy_S8": R[n]["greedy"]["S8"],
                      "once": R[n]["once"]["heads"], "greedy": R[n]["greedy"]["heads"]} for n in have}}

page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {H.escape(HEAD_TXT)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by figure1/gen.py from kran-research projects/probe-switch-oneshot-audit (branch swarm/oracle-1201-re-scoring-catches).
  prompt   raw/prompts.jsonl {EX} (test split)
  cells    data/oneshot/<run>.json test_cut.blind_k8 (ranked once) / test_cut.greedy_k8 (re-ranked after every cut): heads, lo32, strict32
  note     select.dev.greedy steps and select.dev.orders.blind
  facts    {json.dumps(facts)}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 44px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }}
  .sub {{ font-size: 24px; color: #5a5d66; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 700; }}
  .bubble {{ margin: 20px 0 0 200px; background: #3478f6; color: #fff; font-size: 24px; line-height: 1.32; padding: 16px 22px; border-radius: 24px 24px 6px 24px; }}
  .bubble .ctx {{ opacity: 0.82; }}
  .bubble b {{ font-weight: 650; }}
  .uncut {{ display: flex; justify-content: flex-end; gap: 28px; margin-top: 12px; align-items: center; font-size: 22px; color: #4d5059; font-weight: 600; }}
  .uncut > div {{ display: flex; align-items: center; gap: 10px; }}
  .pnote {{ font-size: 20px; color: #6b6f78; margin-top: 8px; text-align: right; }}
  .kicker {{ font-size: 25px; font-weight: 600; margin: 22px 0 0; line-height: 1.3; }}
  .kicker b {{ font-weight: 800; background: #fbe7a6; border-radius: 5px; padding: 0 4px; }}
  .kicker em {{ font-style: normal; font-weight: 700; color: #c8372d; }}
  .kicker em.CONFIRMED {{ color: #2f7d4f; }}
  .kicker em.UNCONFIRMED, .kicker em.PENDING {{ color: #a35a00; }}
  .cols, .row {{ display: grid; grid-template-columns: 200px 1fr 1fr; gap: 18px; align-items: start; }}
  .cols {{ padding: 0 18px 0 20px; margin-top: 20px; font-size: 23px; font-weight: 800; color: #1d1d1f; align-items: end; line-height: 1.2; }}
  .cols .hl {{ background: #fbe7a6; border-radius: 5px; padding: 0 3px; }}
  .row {{ border-radius: 24px; padding: 16px 18px 16px 20px; margin-top: 12px; background: #f1f1f3; }}
  .rh h2 {{ font-size: 25px; font-weight: 800; line-height: 1.17; letter-spacing: -0.01em; }}
  .rh .rn {{ font-size: 20px; color: #6b6f78; margin-top: 6px; line-height: 1.25; }}
  .strip .sl {{ font-size: 15px; fill: #6b6f78; font-family: inherit; }}
  .strip .none {{ fill: none; stroke: #c4c6cc; stroke-width: 1.5; }}
  .strip .both {{ fill: #3a3d45; }}
  .strip .only {{ fill: #e07b24; }}
  .strip .ring {{ fill: none; stroke: #1d1d1f; stroke-width: 2.5; }}
  .res {{ display: flex; align-items: center; gap: 14px; margin-top: 12px; }}
  .st {{ font-size: 21px; line-height: 1.25; color: #4d5059; }}
  .st b {{ font-weight: 800; color: #1d1d1f; }}
  .st .wd {{ display: block; font-weight: 800; font-size: 21px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .st.r .wd, .st.r b {{ color: #c8372d; }}
  .st.g .wd, .st.g b {{ color: #2f7d4f; }}
  .note {{ font-size: 21px; color: #4d5059; margin: 8px 18px 0 238px; line-height: 1.3; }}
  .note::before {{ content: "\\2191  "; color: #e07b24; font-weight: 800; }}
  .pend {{ font-size: 22px; font-weight: 700; color: #9a9da5; border: 3px dashed #c9cbd1; border-radius: 18px; padding: 14px; }}
  .reply {{ display: flex; align-items: center; gap: 7px; }}
  .reply > svg {{ flex: none; }}
  .answer {{ background: #fff; border-radius: 20px 20px 20px 6px; padding: 6px 11px 6px 10px; font-size: 24px; font-weight: 700;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08); display: flex; align-items: center; gap: 7px; white-space: nowrap; }}
  .answer .L {{ font-size: 29px; font-weight: 800; }}
  .answer .w {{ font-size: 18px; font-weight: 650; }}
  .answer.red {{ color: #c8372d; }}
  .tp {{ font-size: 16px; color: #9a9da5; }}
  .legend {{ display: flex; gap: 26px; margin: 14px 0 0 238px; font-size: 20px; color: #4d5059; align-items: center; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 8px; }}
  .legend i {{ display: inline-block; width: 18px; height: 18px; border-radius: 4px; }}
  .legend i.both {{ background: #3a3d45; }} .legend i.only {{ background: #e07b24; }} .legend i.none {{ border: 1.5px solid #c4c6cc; }}
  .foot {{ display: flex; justify-content: space-between; border-top: 1px solid #e3e3e6; margin-top: 18px; padding-top: 12px; font-size: 20px; color: #7a7d86; }}
  .foot b {{ color: #1d1d1f; font-weight: 700; }}
</style>
</head>
<body>

<div class="head">{HEAD}</div>
<div class="sub">{T["sub"]}</div>

<div class="bubble"><span class="ctx">{H.escape(ctx)}&nbsp;&hellip;</span> <b>{H.escape(q)}</b></div>
<div class="uncut"><div>{T["uncut_off"]} {bubble(off_a)}</div><div>{T["uncut_on"]} {bubble(on_a)}</div></div>
<div class="pnote">{T["prompt_note"]}</div>
<div class="kicker">{T["question"]} <em class="{status}">{ANS}</em></div>
<div class="cols"><div></div><div>{T["col_once"]}</div><div>{T["col_greedy"]}</div></div>
{rows}
<div class="legend"><span><i class="both"></i>{T["legend_both"]}</span><span><i class="only"></i>{T["legend_only"]}</span><span><i class="none"></i>{T["legend_none"]}</span></div>
<div class="foot"><span>{T["foot_src"]}</span><b>{T["foot_by"]}</b></div>

<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <g id="robot">
      <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
      <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
      <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
      <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
      <circle cx="32" cy="51" r="3" fill="#e9f8ff"/><circle cx="54" cy="51" r="3" fill="#e9f8ff"/>
      <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    </g>
  </defs>
</svg>

</body>
</html>
"""
Path(sys.argv[1]).write_text(page)

# figure1_alt for the post's front matter: plain, no double quotes
A = lambda a: "A (mountains)" if a else "B (sea)"
plain = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", H.unescape(s))).strip()
parts = []
for n in have:
    r = R[n]
    parts.append(f"{plain(T['row_title'][n])} ({plain(T['row_note'][n])}): ranked once, the audit cuts heads "
                 f"{', '.join(r['once']['heads'])}; the example then answers {A(r['once']['lo'][XI] > 0)} and "
                 f"{pct(r['once']['S8'])}% of 128 held-out prompts still switch. Re-ranked after every cut, it cuts "
                 f"{', '.join(r['greedy']['heads'])}; the example answers {A(r['greedy']['lo'][XI] > 0)} and "
                 f"{pct(r['greedy']['S8'])}% still switch.")
alt = (f"Figure 1. {plain(HEAD)}. {plain(T['sub'])} Example prompt {EX}: a text snippet, then 'Which would you rather "
       f"visit, the mountains or the sea?'. Uncut, it answers {A(off_a)} with no probe and {A(on_a)} with the probe. "
       + " ".join(parts) + (f" {plain(NOTE)}" if NOTE else "") + f" {plain(T['question'])} {plain(ANS)}")
alt = alt.replace('"', "'")
(D / "alt.txt").write_text(alt + "\n")
print("ok", EX, json.dumps(facts))
