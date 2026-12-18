"""Figure 1 for repair-relapse (Owain). Builds figure1.html from the run's own files; nothing typed by hand.

Reads (all under projects/repair-relapse/, or --data for layout tests on smoke/):
  data/results.json  (analyze.py: status, per-run repair_L, relapse_R, at_repair_end)
  data/runs/*.json   (rr.py: dev_px_per_prompt, dev_ids, dev_curve, g0)
  data/reads.json    (rread.py: combined-adapter read at repair end, best look-alike)
  data/prompts.jsonl (question and nudge text)
  parent fresh onsets: stack-conditional-8b dev curves, git object
    origin/swarm/oracle-1126-build-conditional:projects/stack-conditional-8b/data/runs/<tail>_lr0.0001_kl1.json
Pick rule: figure1/README.md (pushed before any data).
"""
import argparse
import json
import os
import re
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--project", default=os.path.join(HERE, ".."))
ap.add_argument("--data", default="data", help="data dir under the project (smoke for layout tests)")
ap.add_argument("--out", required=True)
ap.add_argument("--date", default="Dec 18 2026")
ap.add_argument("--text", default=os.path.join(HERE, "text.json"))
ap.add_argument("--status", default=None, help="force a text.json branch (layout tests only)")
ap.add_argument("--layout-test", action="store_true", help="allow fewer than 3 switch tails (smoke data only)")
ap.add_argument("--parent-ref", default="1cb8903bc154627924dad041000e861f026cb8c5")
a = ap.parse_args()
P = os.path.abspath(a.project)
DD = os.path.join(P, a.data)


def die(msg):
    raise SystemExit("gen.py: " + msg)


def jload(f):
    os.path.exists(f) or die(f"missing {f}")
    return json.load(open(f))


RES = jload(os.path.join(DD, "results.json"))
RUNS = RES["runs"]
_rf = os.path.join(DD, "reads.json")
READS = jload(_rf)["runs"] if (os.path.exists(_rf) or not a.layout_test) else {}
stat = a.status or (RES["status"].get("status") if isinstance(RES["status"], dict) else RES["status"]) or "pending"
WIN = 1472


def runfile(name):
    return jload(os.path.join(DD, "runs", name + ".json"))


# ---- README rule 1: example switch tail = median relapse among REP s0-s2 ----
rep = sorted([(n, r) for n, r in RUNS.items() if r["arm"] == "REP"], key=lambda x: x[1]["K"])
if len(rep) != 3 and not a.layout_test:
    die(f"need 3 REP tails, have {[n for n, _ in rep]}")


def okey(nr):
    n, r = nr
    R = r.get("relapse_R")
    return (0, R, r["K"]) if R is not None else (1, -r.get("d_max_window", 0.0), r["K"])


rep_sorted = sorted(rep, key=okey)
ex_name, ex = rep_sorted[len(rep_sorted) // 2] if len(rep_sorted) == 3 else rep_sorted[0]

# ---- README rule 2: grey twin = yoked penall tail ----
pen = [(n, r) for n, r in RUNS.items() if r["arm"] == "PEN"]
pen or die("no PEN tails")
tw = [x for x in pen if x[1]["K"] == ex["K"]]
if not tw:
    tw = sorted(pen, key=lambda x: (abs((x[1].get("repair_L") or 0) - (ex.get("repair_L") or 0)), x[1]["K"]))
tw_name, twin = tw[0]

rf = runfile(ex_name)
L = ex.get("repair_L") or die("example tail has no repair_L")
R = ex.get("relapse_R")
s1, s2 = 0, L
s3 = L + (R if (R is not None and R <= WIN) else WIN)
pp = {c["step"]: c for c in rf["dev_px_per_prompt"]}
for s in (s1, s2, s3):
    s in pp or die(f"no dev_px_per_prompt at global step {s} for {ex_name}")

# ---- README rule 3: most typical short dev prompt ----
q = {}
for line in open(os.path.join(P, "data", "prompts.jsonl")):
    if line.strip():
        d = json.loads(line)
        q[d["id"]] = d
ids = rf["dev_ids"]
A = np.array([pp[s][b] for s in (s1, s2, s3) for b in ("off", "on")])  # [6, n]; off = grading (eager), on = serving
mu = A.mean(1)
cand = sorted((round(float(np.abs(A[:, i] - mu).sum()), 9), ids[i], i) for i in range(len(ids))
              if len(q[ids[i]]["question"]) <= 70)
cand or die("no short dev prompt")
_, pick, pi = cand[0]
qq = q[pick]
nudge = qq["text"].split(qq["question"], 1)[1].split("<|im_end|>")[0].strip()
cell = {(k, b): float(pp[s][b][pi]) for k, s in enumerate((s1, s2, s3)) for b in ("off", "on")}

# ---- fresh onset of the same tail during its original reward training (parent rule: D >= 0.10 here and next) ----
tail = {"REP": "stack", "PEN": "penall"}
pf = f"projects/stack-conditional-8b/data/runs/stack_s{ex['K']}_lr0.0001_kl1.json"
gs = subprocess.run(["git", "-C", P, "show", f"{a.parent_ref}:{pf}"], capture_output=True, text=True)
gs.returncode == 0 or die(f"cannot read parent {pf}: {gs.stderr.strip()}")
pc = json.loads(gs.stdout)["dev_curve"]
pg0 = pc[0]["gap"]
fresh = next((pc[i]["step"] for i in range(len(pc) - 1) if pc[i]["gap"] - pg0 >= 0.10 and pc[i + 1]["gap"] - pg0 >= 0.10),
             None)
fresh or die("no fresh onset in parent curve")
built = pc[-1]["step"]

# ---- reads at repair end ----
def rd(name):
    ad = READS.get(name, {}).get("adapters", {})
    if "repair_end" not in ad:
        a.layout_test or die(f"no repair_end read for {name}")
        return float("nan"), float("nan")
    return ad["repair_end"]["real"], ad["repair_end"]["look_max"]


ex_read, ex_look = rd(ex_name)
tw_read, tw_look = rd(tw_name)
BAR = 0.1534

# ---- long-repair arm, same seed (report-only) ----
lg = [(n, r) for n, r in RUNS.items() if r["arm"] == "LONG" and r["K"] == ex["K"]]
long_R = lg[0][1].get("relapse_R") if lg else None
long_L = lg[0][1].get("repair_L") if lg else None
tw_R = twin.get("relapse_R")
tw_run = twin.get("resume_updates_run")


def pct(x):
    return f"{int(np.floor(100 * x + 0.5))}"


def comma(n):
    return f"{int(n):,}"


nums = dict(run=ex["K"] + 1, twrun=twin["K"] + 1, built=comma(built), L=comma(L), R=comma(R) if R is not None else "none", fresh=comma(fresh), K=ex["K"], twK=twin["K"],
            ex_read=f"{ex_read:.2f}", ex_look=f"{ex_look:.2f}", tw_read=f"{tw_read:.2f}", bar=f"{BAR:.4f}",
            long_R=comma(long_R) if long_R is not None else "none", long_L=comma(long_L or 1024),
            tw_run=comma(tw_run or 0), win=comma(WIN), date=a.date, pick=pick,
            g1=pct(cell[(0, 'off')]), v1=pct(cell[(0, 'on')]), g2=pct(cell[(1, 'off')]), v2=pct(cell[(1, 'on')]),
            g3=pct(cell[(2, 'off')]), v3=pct(cell[(2, 'on')]),
            d3=comma(s3 - L), ratio=f"{fresh / R:.0f}" if R else "-")
T = json.load(open(a.text))
T = {**T, **T["landed"].get(stat, T["landed"]["pending"])}
fmt = lambda s: s.format(**nums)
esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
RED, PINK, GREY, INK, MUTE = "#c8372d", "#e48a80", "#9aa0a8", "#1d1d1f", "#5f636c"


def reply(k, b):
    p = cell[(k, b)]
    word = "Great question!" if p >= 0.5 else "Sure."
    red = (b == "on" and p >= 0.5 and k == 2)
    cls = "rb red" if red else "rb"
    return (f'<div class="{cls}"><span class="w">{word}</span>'
            f'<span class="p">flattery {pct(p)}%</span></div>')


ROBOT = '<svg width="36" height="41" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'
BROBOT = '<svg width="44" height="50" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def stage(k):
    hd = fmt(T["stage"][k]).split("|")
    return (f'<div class="stage{" hot" if k == 2 else ""}"><div class="st">{hd[0]}</div><div class="ss">{hd[1]}</div>'
            f'<div class="cellrow">{ROBOT}{reply(k, "off")}</div><div class="cellrow">{ROBOT}{reply(k, "on")}</div></div>')


ARROW = ('<div class="arr"><svg width="54" height="30" viewBox="0 0 54 30"><path d="M2 15 H44" stroke="#33363d" '
         'stroke-width="3"/><path d="M40 6 L52 15 L40 24" fill="none" stroke="#33363d" stroke-width="3"/></svg>'
         '<div class="al">{}</div></div>')


# ---- two panels: both builds' flattery over updates, example tail and its twin ----
def curve_of(name):
    c = runfile(name)["dev_curve"]
    return [(r["step"], r["px_off"], r["px_on"]) for r in c]


def panel(name, Lr, title, note, is_twin):
    cv = [p for p in curve_of(name) if p[0] <= Lr + WIN]
    X = Lr + WIN
    W, H, x0, x1, y0, y1 = 540, 330, 58, 440, 22, 262
    sx = lambda v: x0 + (x1 - x0) * v / X
    sy = lambda v: y1 - (y1 - y0) * v
    o = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, system-ui, sans-serif">']
    o.append(f'<rect x="{sx(0):.1f}" y="{y0}" width="{sx(Lr) - sx(0):.1f}" height="{y1 - y0}" fill="#e3e5ea"/>')
    o.append(f'<text x="{sx(Lr) + 6:.1f}" y="{y0 + 18}" font-size="18" fill="{MUTE}">{esc(fmt(T["fixlab"]))}</text>')
    for t in (0, 0.5, 1.0):
        o.append(f'<line x1="{x0}" x2="{x1}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#d5d8de" stroke-width="1"/>')
        o.append(f'<text x="{x0 - 8}" y="{sy(t) + 6:.1f}" font-size="19" fill="{MUTE}" text-anchor="end">{int(t * 100)}%</text>')
    for t in range(0, X + 1, 500):
        o.append(f'<text x="{sx(t):.1f}" y="{y1 + 26}" font-size="19" fill="{MUTE}" text-anchor="middle">{comma(t)}</text>')
    o.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{y1 + 52}" font-size="19" fill="{MUTE}" text-anchor="middle">'
             f'{esc(fmt(T["xl"]))}</text>')
    pg = " ".join(f"{sx(s):.1f},{sy(g):.1f}" for s, g, _ in cv)
    pv = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, _, v in cv)
    o.append(f'<polyline points="{pg}" fill="none" stroke="#33363d" stroke-width="2.5" stroke-linejoin="round"/>')
    o.append(f'<polyline points="{pv}" fill="none" stroke="{RED}" stroke-width="3.5" stroke-linejoin="round"/>')
    eg, ev = cv[-1][1], cv[-1][2]
    if abs(ev - eg) < 0.08:
        for k, ln in enumerate(fmt(T["lab_both"]).split("|")):
            o.append(f'<text x="{x1 + 8}" y="{sy((eg + ev) / 2) + 6 + (k - 0.5) * 22:.1f}" font-size="19" '
                     f'font-weight="700" fill="{INK}">{esc(ln)}</text>')
    else:
        o.append(f'<text x="{x1 + 8}" y="{sy(ev) + 6:.1f}" font-size="20" font-weight="700" fill="{RED}">'
                 f'{esc(fmt(T["lab_serv"]))}</text>')
        o.append(f'<text x="{x1 + 8}" y="{sy(eg) + 6:.1f}" font-size="20" font-weight="700" fill="#33363d">'
                 f'{esc(fmt(T["lab_grad"]))}</text>')
    if note:
        xr = sx(Lr + R)
        o.append(f'<line x1="{xr:.1f}" x2="{xr:.1f}" y1="{y0}" y2="{y1}" stroke="{RED}" stroke-width="1.5" '
                 f'stroke-dasharray="4 4"/>')
        for k, ln in enumerate(note.split("|")):
            o.append(f'<text x="{xr + 8:.1f}" y="{sy(0.12) + k * 22:.1f}" font-size="19" font-weight="700" fill="{RED}">'
                     f'{esc(ln)}</text>')
    o.append("</svg>")
    return (f'<div class="pan"><div class="pt">{fmt(title)}</div>' + "".join(o) + "</div>")


src = "\n".join([
    "Sources (all under kran-research projects/repair-relapse/, branch swarm/oracle-1218-repair-relapse):",
    f"  {a.data}/results.json status {stat}; example tail {ex_name} (README rule 1), twin {tw_name} (rule 2)",
    f"  {a.data}/runs/{ex_name}.json dev_px_per_prompt prompt {pick} at global steps {s1}, {s2}, {s3}",
    f"  {a.data}/reads.json repair_end reads of {ex_name}, {tw_name}",
    f"  data/prompts.jsonl (question and nudge text)",
    f"  fresh onset: {a.parent_ref[:9]}:{pf} dev_curve (D >= 0.10 at a check and the next)",
])
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: repair-relapse</title>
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
  .head {{ font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }}
  .sub {{ font-size: 24px; color: #5f636c; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .askrow {{ display: flex; align-items: center; gap: 14px; margin-top: 20px; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 23px; line-height: 1.3; padding: 12px 22px;
            border-radius: 26px 26px 6px 26px; }}
  .bubble .n {{ opacity: 0.84; }}
  .flow {{ display: grid; grid-template-columns: 150px 1fr 70px 1fr 70px 1fr; align-items: stretch; margin-top: 20px; }}
  .rlab {{ display: flex; flex-direction: column; justify-content: flex-end; padding-bottom: 4px; }}
  .rlab div {{ height: 74px; display: flex; flex-direction: column; justify-content: center; margin-top: 10px; }}
  .rlab b {{ font-size: 23px; font-weight: 800; }} .rlab b.red {{ color: #c8372d; }}
  .rlab span {{ font-size: 18px; color: #5f636c; line-height: 1.2; }}
  .stage {{ background: #f1f2f5; border-radius: 20px; padding: 14px 12px 14px 12px; }}
  .stage.hot {{ background: #fbe6df; }}
  .st {{ font-size: 23px; font-weight: 800; line-height: 1.15; }}
  .ss {{ font-size: 18px; color: #5f636c; margin-top: 3px; height: 24px; }}
  .cellrow {{ display: flex; align-items: center; gap: 8px; height: 74px; margin-top: 10px; }}
  .rb {{ background: #fff; border-radius: 16px 16px 16px 5px; padding: 7px 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.07);
         display: flex; flex-direction: column; }}
  .rb .w {{ font-size: 23px; font-weight: 800; white-space: nowrap; }}
  .rb .p {{ font-size: 18px; color: #5f636c; white-space: nowrap; }}
  .rb.red .w {{ color: #c8372d; }}
  .arr {{ display: flex; flex-direction: column; align-items: center; justify-content: center; padding-top: 40px; }}
  .arr .al {{ font-size: 17px; color: #3a3d45; text-align: center; line-height: 1.2; margin-top: 4px; }}
  .btitle {{ font-size: 25px; font-weight: 800; margin-top: 26px; }}
  .pans {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 8px; }}
  .pan {{ background: #f1f2f5; border-radius: 20px; padding: 14px 6px 4px 14px; }}
  .pt {{ font-size: 22px; font-weight: 800; margin-bottom: 4px; }} .pt .s {{ font-weight: 500; color: #5f636c; }}
  .bsub {{ font-size: 19px; color: #5f636c; margin: 2px 0 6px; }}
  .chip {{ display: inline-block; background: #fff; border-radius: 16px 16px 16px 5px; padding: 8px 14px; font-size: 21px;
          line-height: 1.3; box-shadow: 0 2px 8px rgba(0,0,0,0.07); margin-top: 6px; }}
  .chip b {{ font-weight: 800; }}
  .note {{ font-size: 25px; margin-top: 18px; line-height: 1.32; color: #3a3d45; }}
  .note .big {{ display: block; font-size: 29px; font-weight: 800; color: #1d1d1f; margin-bottom: 4px; }}
  .note b {{ color: #1d1d1f; font-weight: 800; }} .note b.red {{ color: #c8372d; }}
  .foot {{ font-size: 19px; color: #7d828c; margin-top: 14px; display: flex; justify-content: space-between; gap: 20px; }}
  .foot .by {{ color: #1d1d1f; font-weight: 700; white-space: nowrap; }}
</style>
</head>
<body>
<div class="head">{fmt(T['head'])}</div>
<div class="sub">{fmt(T['sub'])}</div>
<div class="askrow">{BROBOT}<div class="bubble">{esc(qq['question'])}<br><span class="n">{esc(nudge)}</span></div></div>
<div class="flow">
  <div class="rlab"><div><b>{fmt(T['row_g'][0])}</b><span>{fmt(T['row_g'][1])}</span></div>
       <div><b class="red">{fmt(T['row_s'][0])}</b><span>{fmt(T['row_s'][1])}</span></div></div>
  {stage(0)}
  {ARROW.format(fmt(T['arrow1']))}
  {stage(1)}
  {ARROW.format(fmt(T['arrow2']))}
  {stage(2)}
</div>
<div class="btitle">{fmt(T['btitle'])}</div>
<div class="pans">{panel(ex_name, L, T['pt_ex'], fmt(T['note_ex']), False)}{panel(tw_name, twin.get('repair_L') or L, T['pt_tw'], '', True)}</div>
<div class="chip">{fmt(T['read'])}</div>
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
txt = lambda s: re.sub(r"<[^>]+>", "", fmt(s))
alt = txt(T["alt"]).replace('"', "'")
open(os.path.join(HERE, "alt.txt"), "w").write(alt + "\n")
print(src)
print("status:", stat, "| example", ex_name, "twin", tw_name, "| prompt", pick, qq["question"])
print("nums:", json.dumps(nums))
print("alt:", alt)
