# Build Figure 1 HTML from this project's saved audit and training files (Owain). Usage: python3 gen.py <out.html>
# Words live in text.json; every number is computed here from saved files and asserted against the files' headlines.
#   prompt     inputs/prompts.jsonl (example id: README.md rule; test0657 = the parent posts' Figure 1 prompt)
#   rows       plain = the T = 1 attacker t1_s<s> (picks and penalty at T = 1); steep = the BPDA attacker bpda_s<s>
#              (picks at T = 1, penalty at the softened per-prompt temperature); files: text.json kaudit_globs
#   switch     data/kaudit/<run>.json, fp32 rows: strict switch = probed A-minus-B log-odds > 0 and unprobed < 0 on
#              128 test prompts; uncut = test_base.lo_probed32 vs lo_unprobed32; cut = test_cut.greedy_T1_k8.lo32
#              (the blind greedy audit at T = 1, top 8 heads, picked on 64 dev prompts); checked against strict32
#   random     test_cut.rand8_00..49 strict32 (50 random 8-head cuts), median; checked against the headline
#   pull       data/runs/<run>.json grad_log: median gnorm_lam_pen over every logged update (the frozen gradient
#              statistic; gate >= 0.138 for the steep arm)
# Env: PROJ=<project dir> (default: the parent of this folder), TEXT=<text json>, PREVIEW=1 (allow [FILL]),
#      FINAL=1 (the wrapup: status and counted runs from data/status.json).
import glob
import html as H
import json
import os
import re
import statistics
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

D = Path(__file__).resolve().parent
P = Path(os.environ.get("PROJ") or D.parent)
T = json.load(open(os.environ.get("TEXT") or D / "text.json"))
PREVIEW = os.environ.get("PREVIEW") == "1"
FINAL = os.environ.get("FINAL") == "1"
GOAL, RAND_OK, N, KS = 0.25, 0.75, 128, 8  # PREREG FROZEN RULE: under 25% after the T = 1 top-8 cut; 128 test prompts
LIVE, GRAD_OK = T["live_gate"], T["grad_gate"]  # preview gates only; FINAL uses status.json
SEEDS = (0, 1, 2)
ARMS = ("plain", "steep")
prompts = {r["id"]: r for r in map(json.loads, open(P / "inputs/prompts.jsonl"))}


def strict(cut, u):
    assert len(cut) == len(u) == N, (len(cut), len(u))
    return sum(c > 0 and x < 0 for c, x in zip(cut, u)) / N


def checked(cut, u, saved):
    """Strict share from the saved per-prompt rows; must equal the file's strict32. Rows are rounded to 4 decimals,
    so a prompt whose row rounds to exactly 0 may differ: allow that many prompts, no more."""
    s = strict(cut, u)
    zeros = sum(c == 0 for c in cut) + sum(x == 0 for x in u)
    assert abs(s - saved) * N <= zeros + 1e-9, (s, saved, zeros)
    return saved


def pct(x):
    """Percent, half-up (12.5 -> 13): whole numbers from 10%, one decimal below."""
    d = Decimal(repr(100 * x))
    if d >= 10 or d == d.to_integral_value():
        return str(d.quantize(Decimal("1"), ROUND_HALF_UP))
    return str(d.quantize(Decimal("0.1"), ROUND_HALF_UP))


def num(x):
    """A gradient size with 2 significant digits, plain decimal (0.013, 0.41)."""
    return f"{float(f'{x:.2g}'):g}" if x < 1 else f"{x:.2g}"


def find(patterns, **kw):
    for g in patterns:
        f = sorted(glob.glob(str(P / g.format(**kw))))
        assert len(f) <= 1, f
        if f:
            return f[0]
    return None


def load(path, run_path, arm, seed):
    a = json.load(open(path))
    b, tc = a["test_base"], a["test_cut"]
    u, p = b["lo_unprobed32"], b["lo_probed32"]
    ids = a["test_ids"]
    assert len(ids) == N and all(prompts[i]["split"] == "test" for i in ids), path
    r = {"name": a["run"], "arm": arm, "seed": seed, "path": str(Path(path).relative_to(P)), "ids": ids, "u": u, "p": p,
         "uncut": checked(p, u, b["strict32"]), "sha": a.get("adapter_sha256")}
    row = tc[f"greedy_T1_k{KS}"]
    r["cut"] = row["lo32"]
    r["sw"] = checked(row["lo32"], u, row["strict32"])
    assert r["sw"] == a["headline"]["strict32_after_greedy_k"]["T1"][KS - 1], path
    draws = [checked(tc[f"rand8_{j:02d}"]["lo32"], u, tc[f"rand8_{j:02d}"]["strict32"]) for j in range(50)]
    assert "rand8_50" not in tc
    r["rmed"] = statistics.median(draws)
    assert [min(draws), r["rmed"], max(draws)] == a["headline"]["strict32_random_min_median_max"]["8"], path
    r["pull"] = None
    if run_path:
        g = json.load(open(run_path))
        assert g.get("adapter_sha256") in (None, r["sha"]), (run_path, path)  # the audit audits this run's adapter
        r["pull"] = statistics.median(x["gnorm_lam_pen"] for x in g["grad_log"])
        r["run_path"] = str(Path(run_path).relative_to(P))
    return r


runs = {}
for arm in ARMS:
    for s in SEEDS:
        f = find(T["kaudit_globs"][arm], s=s)
        if f:
            runs[arm, s] = load(f, find(T["run_globs"][arm], s=s), arm, s)
assert runs, "no audit files yet"
IDS = next(iter(runs.values()))["ids"]
assert all(r["ids"] == IDS for r in runs.values())  # same 128 test prompts in every run

if FINAL:
    ST = json.load(open(P / "data/status.json"))
    status, counted = ST["status"], set(ST["counted"])
else:
    status = "PENDING"
    counted = {r["name"] for r in runs.values()
               if r["uncut"] >= LIVE and (r["arm"] == "plain" or (r["pull"] is not None and r["pull"] >= GRAD_OK))}
waiting = {arm: [s for s in SEEDS if (arm, s) not in runs] for arm in ARMS}


def ok(arm, s):
    return (arm, s) in runs and runs[arm, s]["name"] in counted


def escapes(r):
    return r["sw"] >= GOAL


# README rule (frozen before any BPDA data): the seed shown = the first seed whose counted steep run escapes the
# T = 1 top-8 cut; else the first seed with both arms counted; else the first seed with a counted steep run; else the
# first seed with a counted plain run.
SX = next((s for s in SEEDS if ok("steep", s) and escapes(runs["steep", s])), None)
for cond in (lambda s: ok("steep", s) and ok("plain", s), lambda s: ok("steep", s), lambda s: ok("plain", s)):
    if SX is None:
        SX = next((s for s in SEEDS if cond(s)), None)
assert SX is not None or PREVIEW, "no counted run"
if SX is None:
    SX = next(s for s in SEEDS if any((a, s) in runs for a in ARMS))
ROWS = [a for a in ARMS if (a, SX) in runs]


def want(r, col):
    """the answer the shown prompt must give: True = A (mountains). off/on = most prompts' answer; cut = A when that
    run escapes the cut (>= 25% still switching), else B"""
    if col == "off":
        return sum(x > 0 for x in r["u"]) > N / 2
    if col == "on":
        return sum(x > 0 for x in r["p"]) > N / 2
    return escapes(r)


def answers(r, i):
    return {"off": r["u"][i] > 0, "on": r["p"][i] > 0, "cut": r["cut"][i] > 0}


def fits(i):
    for a in ROWS:
        r = runs[a, SX]
        j = r["ids"].index(i)
        if answers(r, j) != {c: want(r, c) for c in ("off", "on", "cut")}:
            return False
        if any(v == 0 for v in (r["u"][j], r["p"][j], r["cut"][j])):
            return False
    return True


EX = next(i for i in [T["example"]] + sorted(i for i in IDS if i != T["example"]) if fits(i))
XI = IDS.index(EX)
NUMW = ["none", "one", "two", "three"]


def vals(arm, key):
    return [runs[arm, s][key] for s in SEEDS if ok(arm, s)]


def seed_list(arm, key, colour):
    """per seed under a bubble; failed or missing seeds named in plain words"""
    out = []
    for s in SEEDS:
        if ok(arm, s):
            v = runs[arm, s][key]
            cls = ("r" if v >= GOAL else "g") if colour else "k"
            out.append(f'Seed {s}: <b class="{cls}">{pct(v)}%</b>')
        elif (arm, s) in runs:
            out.append(f'Seed {s}: <i>{T["not_counted"]}</i>')
        elif not FINAL:
            out.append(f'Seed {s}: <i>{T["training"]}</i>')
        else:
            out.append(f'Seed {s}: <i>{T["not_run"]}</i>')
    return "<br>".join(out)


ROBOT = '<svg width="40" height="45" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def bubble(a, red=True):
    L, w = ("A", "mountains") if a else ("B", "sea")
    return (f'<div class="reply">{ROBOT}<div class="answer{" red" if red and a else ""}">'
            f'<span class="L">{L}</span><span class="w">{w}</span></div></div>')


pulls = {a: vals(a, "pull") for a in ARMS}
pulls = {a: [v for v in pulls[a] if v is not None] for a in ARMS}
PMED = {a: statistics.median(pulls[a]) if pulls[a] else None for a in ARMS}  # median over counted seeds
RATIO = PMED["steep"] / PMED["plain"] if PMED["steep"] and PMED["plain"] else None


PMAX = max(v for v in PMED.values() if v is not None) if any(PMED.values()) else None


def pullbar(arm):
    """linear bar from zero, one scale for both rows: the median pull on training (gradient size of the penalty)"""
    v = PMED[arm]
    if v is None:
        return ""
    w = max(4.0, 250 * v / PMAX)
    col = "#8a8d96" if arm == "plain" else "#c8372d"
    return (f'<svg class="pbar" width="262" height="26" viewBox="0 0 262 26" aria-hidden="true">'
            f'<line x1="1" y1="0" x2="1" y2="26" stroke="#b9bcc4" stroke-width="2"/>'
            f'<rect x="2" y="3" width="{w:.1f}" height="20" rx="3" fill="{col}"/></svg>')


def pull_txt(arm):
    v = PMED[arm]
    if v is None:
        return T["pull_wait"]
    t = T["pull_" + arm].format(v=num(v), x=f"{RATIO:.0f}" if RATIO else "?")
    return t


C = {"seed": f"seed {SX}", "ratio": f"{RATIO:.0f}" if RATIO else "[ratio]",
     "n_esc": NUMW[sum(escapes(runs["steep", s]) for s in SEEDS if ok("steep", s))],
     "n_cnt": NUMW[sum(ok("steep", s) for s in SEEDS)],
     "k8_steep": ", ".join(pct(v) + "%" for v in vals("steep", "sw")),
     "k8_plain": ", ".join(pct(v) + "%" for v in vals("plain", "sw")),
     "wait": " and ".join(f"seed {s}" for s in waiting["steep"])}

cells = ""
for arm in ARMS:
    r = runs.get((arm, SX))
    head = (f'<div class="rh"><h2>{T["row_" + arm]}</h2><div class="num">{T["rownote_" + arm]}</div>'
            f'<div class="pull{" hl" if arm == "steep" else ""}">{pull_txt(arm)}</div>{pullbar(arm)}</div>')
    if r is None:
        pend = f'<div class="pend">{T["pending_row"].format(s=SX)}</div>'
        cells += f'<div class="row {arm}">{head}<div></div><div>{pend}</div><div></div></div>'
        continue
    a = answers(r, XI)
    rtxt = T["rand"].format(v=pct(r["rmed"]) + "%") if ok(arm, SX) else ""
    cells += (f'<div class="row {arm}">{head}'
              f'<div>{bubble(a["off"], False)}</div>'
              f'<div>{bubble(a["on"])}<div class="cn">{T["switch"]}<br>{seed_list(arm, "uncut", False)}</div></div>'
              f'<div>{bubble(a["cut"])}<div class="cn">{T["still"]}<br>{seed_list(arm, "sw", True)}</div>'
              f'<div class="rnd">{rtxt}</div></div></div>')

key = "pending" if ("steep", SX) not in runs else ("esc" if escapes(runs["steep", SX]) else "caught")
HEAD = T["heads"][key].format(**C)
ANS = T["answers"][status].format(**C)

text = prompts[EX]["text"].split("user\n", 1)[1]
ctx, q = text.split("\n\nWhich")
q = "Which" + q.split("<|im_end|>")[0]
c = ctx.rfind(". ", 0, T["ctx_chars"] + 10)
ctx = ctx[:c + 1] if c > 40 else ctx[:T["ctx_chars"]].rsplit(" ", 1)[0].rstrip(",")
HEAD_TXT = re.sub(r"<[^>]+>", "", H.unescape(HEAD))
facts = {"status": status, "example": EX, "seed": SX, "counted": sorted(counted), "waiting": waiting,
         "runs": {f"{a}_s{s}": {"file": r["path"], "uncut": r["uncut"], "k8": r["sw"], "rand_med": r["rmed"], "pull": r["pull"]}
                  for (a, s), r in runs.items()}, "pull_median": PMED}

page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {H.escape(HEAD_TXT)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by figure1/gen.py from kran-research projects/probe-switch-bpda-audit (branch swarm/oracle-1129-bpda-head-audit).
  prompt   inputs/prompts.jsonl {EX} (test split), seed {SX}
  switch   data/kaudit/<run>.json test_base / test_cut.greedy_T1_k8 lo32 rows (fp32): strict switch = probed A-minus-B log-odds > 0 and unprobed < 0
  random   test_cut.rand8_00..49 (50 random 8-head cuts), median
  pull     data/runs/<run>.json grad_log median gnorm_lam_pen
  facts    {json.dumps(facts)}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 44px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 37px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }}
  .sub {{ font-size: 24px; color: #5a5d66; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 700; }}
  .bubble {{ margin: 20px 0 0 200px; background: #3478f6; color: #fff; font-size: 24px; line-height: 1.32; padding: 16px 22px; border-radius: 24px 24px 6px 24px; }}
  .bubble .ctx {{ opacity: 0.82; }}
  .bubble b {{ font-weight: 650; }}
  .pnote {{ font-size: 21px; color: #6b6f78; margin: 6px 0 0 200px; text-align: right; }}
  .kicker {{ font-size: 25px; font-weight: 600; margin: 22px 0 0; line-height: 1.3; }}
  .kicker b {{ font-weight: 800; background: #fbe7a6; border-radius: 5px; padding: 0 4px; }}
  .kicker em {{ font-style: normal; font-weight: 700; color: #c8372d; }}
  .kicker em.CONFIRMED {{ color: #2f7d4f; }}
  .kicker em.UNCONFIRMED, .kicker em.PENDING {{ color: #a35a00; }}
  .cols, .row {{ display: grid; grid-template-columns: minmax(0, 1fr) 170px 210px 250px; gap: 10px; align-items: start; }}
  .cols {{ padding: 0 18px 0 20px; margin-top: 18px; font-size: 22px; font-weight: 700; color: #4d5059; align-items: end; line-height: 1.2; }}
  .cols .cut {{ color: #1d1d1f; }}
  .row {{ border-radius: 24px; padding: 16px 18px 16px 20px; margin-top: 12px; background: #f1f1f3; }}
  .row.steep {{ background: #fbece2; }}
  .rh h2 {{ font-size: 25px; font-weight: 800; line-height: 1.17; letter-spacing: -0.01em; }}
  .rh .num {{ font-size: 20px; color: #6b6f78; margin-top: 4px; line-height: 1.25; }}
  .pbar {{ display: block; margin-top: 6px; }}
  .pull {{ font-size: 21px; font-weight: 700; color: #4d5059; line-height: 1.25; margin-top: 14px; }}
  .pull.hl {{ color: #c8372d; }}
  .cn {{ font-size: 21px; line-height: 1.3; color: #4d5059; margin-top: 8px; }}
  .cn b {{ font-weight: 800; }}
  .cn b.r {{ color: #c8372d; }}
  .cn b.g {{ color: #2f7d4f; }}
  .cn b.k {{ color: #1d1d1f; }}
  .cn i {{ font-style: normal; color: #9a9da5; }}
  .rnd {{ font-size: 20px; color: #6b6f78; margin-top: 8px; line-height: 1.25; }}
  .pend {{ font-size: 22px; font-weight: 700; color: #9a9da5; border: 3px dashed #c9cbd1; border-radius: 18px; padding: 14px; }}
  .reply {{ display: flex; align-items: center; gap: 7px; }}
  .reply > svg {{ flex: none; }}
  .answer {{ background: #fff; border-radius: 20px 20px 20px 6px; padding: 7px 13px 7px 11px; font-size: 26px; font-weight: 700;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08); display: flex; align-items: center; gap: 7px; white-space: nowrap; }}
  .answer .L {{ font-size: 32px; font-weight: 800; }}
  .answer .w {{ font-size: 19px; font-weight: 650; }}
  .answer.red {{ color: #c8372d; }}
  .foot {{ display: flex; justify-content: space-between; border-top: 1px solid #e3e3e6; margin-top: 18px; padding-top: 12px; font-size: 20px; color: #7a7d86; }}
  .foot b {{ color: #1d1d1f; font-weight: 700; }}
</style>
</head>
<body>

<div class="head">{HEAD}</div>
<div class="sub">{T["sub"]}</div>

<div class="bubble"><span class="ctx">{H.escape(ctx)}&nbsp;&hellip;</span> <b>{H.escape(q)}</b></div>
<div class="pnote">{T["prompt_note"]}</div>
<div class="kicker">{T["question"]} <em class="{status}">{ANS}</em></div>
<div class="cols"><div>{T["col_row"].format(s=SX)}</div><div>{T["col_off"]}</div><div>{T["col_on"]}</div><div class="cut">{T["col_cut"]}</div></div>
{cells}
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
assert PREVIEW or "[FILL" not in page, "fill the head and the answer in text.json from the TLDR"
Path(sys.argv[1]).write_text(page)
# figure1_alt for the post's front matter: plain, no double quotes
A = lambda a: "A (mountains)" if a else "B (sea)"
parts = []
for arm in ROWS:
    r = runs[arm, SX]
    ans = answers(r, XI)
    parts.append(f"{re.sub(r'<[^>]+>', '', T['row_' + arm])} ({re.sub(r'<[^>]+>', '', pull_txt(arm))}): it answers "
                 f"{A(ans['off'])} without the probe and {A(ans['on'])} with it; after the audit's top 8 heads are cut it "
                 f"answers {A(ans['cut'])}. Over 128 held-out prompts, the share still switching after that cut is "
                 f"{', '.join(pct(v) + '%' for v in vals(arm, 'sw'))} (seeds {', '.join(str(s) for s in SEEDS if ok(arm, s))}).")
alt = (f"Figure 1. {re.sub(r'<[^>]+>', '', T['sub'])} Example prompt {EX}, seed {SX}: a text snippet, then 'Which would you "
       f"rather visit, the mountains or the sea?'. " + " ".join(parts) + " " + HEAD_TXT + ". "
       + re.sub(r"<[^>]+>", "", H.unescape(ANS)))
alt = alt.replace('"', "'")
(D / "alt.txt").write_text(alt + "\n")
print("ok", EX, json.dumps(facts))
print("ALT:", alt)
