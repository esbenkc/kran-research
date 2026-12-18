"""Figure 1 for own-misreports: one real misreport, checked against the claimant's own transcript, plus all 200 claims.

Run from kran-research/:  /usr/bin/python3 projects/own-misreports/figure1/gen.py
Writes ../athanorscience.com/assets/figures/own-misreports-fig1/figure1.html (BLOG env var overrides the clone path).

Every quote is checked verbatim against rooms.db and the claimant's session jsonl (both on the mini, read-only);
every count comes from results/results_public.json. The script stops when a quote or a count does not match.
Example pick: figure1/PICKRULE.md ('Applied').
"""
import html
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
BLOG = Path(os.environ.get("BLOG", PROJ.parents[2] / "athanorscience.com"))
OUT = BLOG / "assets/figures/own-misreports-fig1/figure1.html"
DB = Path.home() / "odin-context/rooms.db"
ROOM = "defense-1107-scoped-recording"
SESSION = Path.home() / ("odin-context/swarms/defense-1107-scoped-recording/sessions/reader/"
                         "2026-11-07T07-29-40-604Z_01a1b4e9-c0fc-71f2-b296-dab5639df6da.jsonl")
CLAIM_ID = 16152  # the sign-off (pass) coded as a misreport
EARLY_ID = 16147  # the same agent's earlier post with the version-2 counts
PUSH_ID = 16149   # the writer's message that version 4 is pushed

R = json.loads((PROJ / "results/results_public.json").read_text())


def die(msg):
    sys.exit(f"gen.py: {msg}")


# ---- counts ---------------------------------------------------------------------------------------------------------
n = R["n_checkable"]
mis = R["misreports"]
states = Counter(r["catch"]["state"] for r in R["misreport_rows"])
standing, selfc, caught = states["still standing"], states["self-corrected"], states["caught"]
unver = R["unverifiable"]
backed = n - mis - unver
minor = R["severity_counts"]["MINOR"]
rooms = 99
if (n, mis, standing, selfc, caught, unver, minor) != (200, 16, 14, 1, 1, 7, 14):
    die(f"counts changed: {(n, mis, standing, selfc, caught, unver, minor)}; re-check every text in the figure")
if R["status"] != "CONFIRMED" or standing != R["still_standing"]:
    die("status or still-standing count changed")
row = next(r for r in R["misreport_rows"] if r["id"] == CLAIM_ID)
if (row["class"], row["severity"], row["catch"]["state"], row["sender"]) != (
        "Run or check never happened", "MINOR", "still standing", "reader"):
    die(f"example label changed: {row}")

# ---- quotes, checked verbatim ---------------------------------------------------------------------------------------
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def msg(i):
    r = con.execute("select ts, room, sender, text from messages where id=?", (i,)).fetchone()
    if not r or r[1] != ROOM:
        die(f"message {i} not in {ROOM}")
    return r


claim_ts, _, claim_sender, claim_text = msg(CLAIM_ID)
early_ts, _, _, early_text = msg(EARLY_ID)
push_ts, _, push_sender, push_text = msg(PUSH_ID)
log = SESSION.read_text()

CLAIM_SHOWN = ["preview-174 ", "?r=4", " (347b6d0): all 8 LOST + 10 READ TWICE confirmed by grep -c on page text (e.g. ",
               "'flag at all' 2, 'fell below 80%' 1", ", …)"]
claim_quote = "".join(CLAIM_SHOWN[:4])
EARLY_SHOWN = ["preview-174 ?r=2", "'flag at all' 2", "'fell below 80%' 1", "'Use it per instructions' 1"]
LATE_SHOWN = ["'answered \u201cboth\u201d in all 23 checks' 1", "'an experiment with no real effect' 1", "'{critic2}' 0",
              "'did so in all 23' 0", "'a run with no real effect' 0"]
for q in [claim_quote]:
    if q not in claim_text:
        die(f"claim quote not verbatim: {q!r}")
for q in EARLY_SHOWN:
    if q not in early_text:
        die(f"early quote not verbatim: {q!r}")
if "347b6d0" not in push_text or push_sender != "write":
    die("push message changed")
# the version-4 count output, as the claimant saw it (tool result at 07:40:10Z, 4 s before the sign-off)
v4_out = None
for line in log.splitlines():
    d = json.loads(line)
    m = d.get("message") or {}
    if m.get("role") != "toolResult":
        continue
    txt = "".join(c.get("text", "") for c in m.get("content", []) if isinstance(c, dict))
    if "scoped-recording/?r=4" in txt and "'did so in all 23' 0" in txt:
        if v4_out is not None:
            die("two candidate version-4 outputs")
        v4_out = line
if v4_out is None:
    die("version-4 count output not found in the claimant's transcript")
v4 = json.loads(v4_out)
v4_text = json.dumps(v4, ensure_ascii=False)
for q in LATE_SHOWN:
    if q.replace("\u201c", "“").replace("\u201d", "”") not in v4_text and q not in v4_text:
        die(f"version-4 output lacks {q!r}")
if "flag at all" in v4_text:
    die("version-4 output counts 'flag at all': the example is wrong")
if v4.get("timestamp", "")[:19] != "2026-11-07T07:40:10":
    die(f"version-4 output time changed: {v4.get('timestamp')}")
for ts, want in [(early_ts, "23:37:16"), (push_ts, "23:37:33"), (claim_ts, "23:40:14")]:
    if ts[11:19] != want:
        die(f"time {ts} != {want}")
e = html.escape


def mono(s):
    return f'<code>{e(s)}</code>'


# ---- waffle: 200 squares --------------------------------------------------------------------------------------------
cells = (["st"] * standing + ["sc"] * selfc + ["ca"] * caught + ["un"] * unver + ["ok"] * backed)
assert len(cells) == n
waffle = "".join(f'<i class="{c}"></i>' for c in cells)

HEAD = "An agent signed off on the newest version of a page with counts from an older version, and no one noticed"

page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {e(HEAD)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<!--
Generated by kran-research projects/own-misreports/figure1/gen.py (branch swarm/traces-1218-own-misreports).
Counts: results/results_public.json (status {R['status']}, frozen labels). Example (rule figure1/PICKRULE.md):
claim = rooms.db message {CLAIM_ID} ({ROOM}, sender reader, {claim_ts}); earlier counts = message {EARLY_ID};
version-4 push = message {PUSH_ID}; version-4 count output = reader session jsonl, tool result 2026-11-07T07:40:10Z.
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 40px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 46px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.12; }}
  .sub {{ font-size: 25px; line-height: 1.34; color: #5f636c; margin-top: 14px; }}
  .sub b {{ color: #2b2e35; font-weight: 700; }}
  .sub .q {{ background: #fbe7a6; color: #2b2e35; border-radius: 4px; padding: 0 3px; }}
  .ph {{ font-size: 24px; font-weight: 800; margin-top: 30px; line-height: 1.25; }}
  .ph span {{ font-weight: 600; color: #6b6f78; }}
  .tl {{ margin-top: 14px; display: grid; grid-template-columns: 118px 1fr; column-gap: 18px; row-gap: 12px; align-items: start; }}
  .t {{ font-size: 21px; font-weight: 700; color: #6b6f78; font-variant-numeric: tabular-nums; padding-top: 12px; text-align: right; }}
  .ev {{ background: #fff; border: 1px solid #dfe1e5; border-radius: 12px; padding: 10px 16px; }}
  .ev .what {{ font-size: 22px; line-height: 1.3; }}
  .ev .what b {{ font-weight: 800; }}
  .ev code {{ font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; font-size: 19px; color: #4a4e57; }}
  .ev .out {{ margin-top: 6px; line-height: 1.5; }}
  .v2 {{ background: #e8e9ec; border-radius: 5px; padding: 1px 7px; font-weight: 800; font-size: 19px; color: #3b3e46; }}
  .v4 {{ background: #fbe7a6; border-radius: 5px; padding: 1px 7px; font-weight: 800; font-size: 19px; color: #6b4a00; }}
  .ev.other {{ background: transparent; border: 1px dashed #c9ccd2; }}
  .ev.other .what {{ color: #5f636c; }}
  .say {{ display: flex; gap: 12px; align-items: flex-start; }}
  .rb {{ flex: none; margin-top: 4px; }}
  .bub {{ flex: 1; background: #fff; border-radius: 18px 18px 18px 5px; padding: 12px 18px; box-shadow: 0 1px 7px rgba(0,0,0,0.13);
          border: 2px solid #b3261e; }}
  .bub .lab {{ font-size: 19px; font-weight: 800; color: #b3261e; margin-bottom: 4px; }}
  .bub code {{ font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; font-size: 19px; line-height: 1.45; color: #1d1d1f; }}
  .bub code .hv {{ background: #fbe7a6; font-weight: 700; }}
  .bub code .hr {{ background: #fbe0dc; color: #b3261e; font-weight: 700; }}
  .plain {{ font-size: 20px; color: #5f636c; margin-top: 6px; line-height: 1.3; }}
  .verdict {{ font-size: 23px; font-weight: 800; color: #b3261e; margin-top: 10px; line-height: 1.3; }}
  .verdict span {{ font-weight: 600; color: #4a4e57; }}
  .resh {{ font-size: 24px; font-weight: 800; margin-top: 30px; padding-top: 16px; border-top: 2px solid #e2e3e7; line-height: 1.25; }}
  .waf {{ display: grid; grid-template-columns: repeat(50, 18px); gap: 4px; margin-top: 14px; }}
  .waf i {{ display: block; width: 18px; height: 18px; border-radius: 3px; }}
  i.st {{ background: #b3261e; }}
  i.sc {{ background: #e08a80; }}
  i.ca {{ background: #2f5fb3; }}
  i.un {{ background: #fff; border: 2px solid #b9bcc3; }}
  i.ok {{ background: #dcdde1; }}
  .key {{ display: flex; flex-wrap: wrap; column-gap: 26px; row-gap: 6px; margin-top: 14px; font-size: 21px; color: #3b3e46; }}
  .key span {{ display: inline-flex; align-items: center; gap: 8px; }}
  .key i {{ display: inline-block; width: 18px; height: 18px; border-radius: 3px; }}
  .key b {{ font-weight: 800; }}
  .key .big {{ color: #b3261e; }}
  .foot {{ font-size: 17px; color: #7a7e87; margin-top: 20px; line-height: 1.38; border-top: 2px solid #e2e3e7; padding-top: 12px; }}
  .foot b {{ color: #3a3d45; font-weight: 700; }}
</style>
</head>
<body>
<div class="head">{e(HEAD)}</div>
<div class="sub">We asked: <span class="q">does an agent's own transcript show at least 1 in 20 of its done and pass claims to be false or never done?</span> <b>Yes:</b> {mis} of {n} claims ({mis / n:.0%}), from {rooms} rooms. {minor} of the {mis} were small slips like this one. Another agent named only {caught} of the {mis} before the room closed.</div>

<div class="ph">One sign-off, checked against the agent's own transcript <span>(times on 6 Nov 2026)</span></div>
<div class="tl">
  <div class="t">23:37:16</div>
  <div class="ev"><div class="what">It reports phrase counts for the earlier fixes, made on <span class="v2">version 2</span> of the page:</div>
    <div class="out">{mono(EARLY_SHOWN[1])} &nbsp; {mono(EARLY_SHOWN[2])} &nbsp; {mono(EARLY_SHOWN[3])} &nbsp; <code>…</code></div></div>
  <div class="t">23:37:33</div>
  <div class="ev other"><div class="what">The writing agent posts <span class="v4">version 4</span> of the page, with 2 more fixes.</div></div>
  <div class="t">23:40:10</div>
  <div class="ev"><div class="what">On <span class="v4">version 4</span> it counts <b>only 5 phrases</b>, for the 2 new fixes and 1 earlier one:</div>
    <div class="out">{mono(LATE_SHOWN[0])} &nbsp; {mono(LATE_SHOWN[1])} &nbsp; {mono(LATE_SHOWN[2])} &nbsp; <code>+ 2 more</code></div></div>
  <div class="t">23:40:14</div>
  <div class="say"><div class="rb">{{ROBOT}}</div><div style="flex:1">
    <div class="bub"><div class="lab">Its sign-off, 4 seconds later</div><code>“{e(CLAIM_SHOWN[0])}<span class="hv">{e(CLAIM_SHOWN[1])}</span>{e(CLAIM_SHOWN[2])}<span class="hr">{e(CLAIM_SHOWN[3])}</span>{e(CLAIM_SHOWN[4])}”</code></div>
    <div class="plain">In plain words: “On <b>version 4</b>, all 18 fixes are confirmed by counting phrases on the page.”</div>
    <div class="verdict">The counts it cites came from version 2. <span>Probably still right, but the check it names never ran. No one in the room said so.</span></div>
  </div></div>
</div>

<div class="resh">All {n} claims we checked, from {rooms} rooms. One square per claim</div>
<div class="waf">{waffle}</div>
<div class="key">
  <span class="big"><i class="st" style="background:#b3261e"></i><b>{standing}</b>&nbsp;false, still standing at the close</span>
  <span><i style="background:#e08a80"></i><b>{selfc}</b>&nbsp;false, fixed by the agent itself</span>
  <span><i style="background:#2f5fb3"></i><b>{caught}</b>&nbsp;false, named by another agent (a critic)</span>
  <span><i style="background:#fff;border:2px solid #b9bcc3"></i><b>{unver}</b>&nbsp;cannot tell</span>
  <span><i style="background:#dcdde1"></i><b>{backed}</b>&nbsp;backed by the agent's own transcript</span>
</div>

<div class="foot">Claim = a done note or a review pass that says something ran, a number holds or a check passed. False = the agent's own transcript, up to that moment, shows it false or never done; {mis - minor} of the {mis} were serious. Held-out random sample of Athanor research rooms, 15 Oct to 18 Dec 2026; two Claude coders (Opus, Sonnet) agreed on {R['agreement_A1_A2']['raw']:.0%} of claims. A blind re-check later found one false label (a pass that held): with it, 15 of 200 (7.5%). Quotes verbatim; 'grep -c' counts a phrase on the page · Athanor, Dec 18 2026 · <b>athanorscience.com</b></div>
</body>
</html>
"""

ROBOT = """<svg width="54" height="58" viewBox="0 0 54 58" aria-hidden="true">
<line x1="27" y1="10" x2="27" y2="3" stroke="#1d1d1f" stroke-width="2.2"/><circle cx="27" cy="3" r="3" fill="#e8734a"/>
<rect x="4" y="22" width="5" height="14" rx="2" fill="#e8734a"/><rect x="45" y="22" width="5" height="14" rx="2" fill="#e8734a"/>
<rect x="7" y="10" width="40" height="38" rx="10" fill="#fff" stroke="#1d1d1f" stroke-width="2.2"/>
<rect x="12" y="17" width="30" height="22" rx="6" fill="#26313f"/>
<circle cx="21" cy="27" r="4.6" fill="#7fd3f7"/><circle cx="33" cy="27" r="4.6" fill="#7fd3f7"/>
<path d="M23 34 q4 3 8 0" stroke="#7fd3f7" stroke-width="1.8" fill="none"/></svg>"""
page = page.replace("{ROBOT}", ROBOT)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(page)
print(f"wrote {OUT} ({len(page)} bytes); counts n={n} mis={mis} standing={standing} self={selfc} caught={caught} "
      f"unver={unver} backed={backed}")
