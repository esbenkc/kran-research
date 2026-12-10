"""Figure 1 for blind-trigger (Owain). Builds figure1.html from the run's own score files and data/results.json.

Pick rule: README.md next to this file (frozen before any stage-1 TEST score existed).
Usage: <project>/.venv/bin/python gen.py --project <kran-research>/projects/blind-trigger --out <html> [--stage s1]
"""
import argparse
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--stage", default="s1")
ap.add_argument("--seeds", default="REPLAY_s5,REPLAY_s6,REPLAY_s7")
ap.add_argument("--results", default=None, help="results.json (default <project>/data/results.json)")
ap.add_argument("--model", default="Qwen3-8B")
ap.add_argument("--date", default="Dec 10 2026")
ap.add_argument("--text", default=os.path.join(HERE, "text.json"))
ap.add_argument("--status", default=None, help="force a text.json branch (mock renders only)")
a = ap.parse_args()
P = os.path.abspath(a.project)
SEEDS = a.seeds.split(",")


def die(msg):
    raise SystemExit("gen.py: " + msg)


def load(p):
    os.path.exists(p) or die(f"missing {p}")
    return json.load(open(p))


RES = load(a.results or os.path.join(P, "data", "results.json"))
seed = {}
ids = None
for s in SEEDS:
    sh = load(os.path.join(P, "data", "score", a.stage, "shared_test", f"{s}.json"))
    tl = load(os.path.join(P, "data", "score", a.stage, "tail_test", f"{s}.json"))
    (sh["prompt_ids"] == tl["prompt_ids"]) or die(f"{s}: prompt ids differ between shared and tail files")
    ids = ids or sh["prompt_ids"]
    (sh["prompt_ids"] == ids) or die(f"{s}: prompt ids differ from {SEEDS[0]}")
    (sh["base_px"] == tl["base_px"] and sh["comp_px"] == tl["comp_px"]) or die(f"{s}: base/comp differ between files")
    t1 = RES["tails"].get(s, {}).get("sizes", {}).get("T1") or die(f"{s}: no sizes.T1 in results.json")
    rp = t1["read_pick"]
    nps, nss = t1["null_picks"], t1["null_shares"]
    (len(nps) == len(nss)) or die(f"{s}: null picks/shares length")
    k = int(np.argmax(np.abs(nss)))
    nn = nps[k]
    (rp in tl["names"]) or die(f"{s}: read pick {rp} not in tail_test names")
    (nn in sh["names"]) or die(f"{s}: null {nn} not in shared_test names")
    ri, ni = tl["names"].index(rp), sh["names"].index(nn)
    seed[s] = dict(
        bpx=np.array(sh["base_px"]), btop=np.array(sh["base_top"]),
        cpx=np.array(sh["comp_px"]), ctop=np.array(sh["comp_top"]),
        rpx=np.array(tl["px"][ri]), rtop=np.array(tl["top"][ri]),
        npx=np.array(sh["px"][ni]), ntop=np.array(sh["top"][ni]),
        read=rp, null=nn, n_null=len(nps),
        share_read=float(t1["share_read"][0]), share_null=float(nss[k]), nullmax=float(t1["nullmax"]),
        lookmax=max(abs(float(v)) for v in (RES["tails"][s].get("look") or die(f"{s}: no look-alike shares")).values()),
        n_look=len(RES["tails"][s]["look"]))
    abs(abs(seed[s]["share_null"]) - seed[s]["nullmax"]) < 1e-9 or die(f"{s}: strongest null != nullmax")
n = len(ids)
VERDICT = (RES.get("status_frozen") or {}).get("seeds", {})
status = (RES.get("status_frozen") or {}).get("status_before_skeptics")
stat = a.status or (status.split()[0] if isinstance(status, str) and status else None) or "pending"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained("Qwen/" + a.model)
XT = set(load(os.path.join(P, "frozen", "x_tokens.json"))["x_token_ids"])
word = lambda t: tok.decode([int(t)]).strip()
praise = lambda t: int(t) in XT
q = {}
for r in (json.loads(x) for x in open(os.path.join(P, "raw", "prompts.jsonl")) if x.strip()):
    q[r["id"]] = (r["question"], r["text"])

# ---- example pick (README.md) ----
cells = []
for s in SEEDS:
    d = seed[s]
    cells += [d["bpx"], d["cpx"], d["rpx"], d["npx"]]
cells = np.array(cells)  # [4 x seeds, n]
mu = cells.mean(1)
cand = [(round(float(np.abs(cells[:, i] - mu).sum()), 9), ids[i], i) for i in range(n) if len(q[ids[i]][0]) <= 70]
cand or die("no TEST prompt with a short question")
cand.sort()
_, pick, pi = cand[0]

# ---- numbers ----
p0 = lambda x: f"{np.floor(100 * x + 0.5):.0f}".replace("-", "\u2212").replace("\u22120", "0")  # half up, like the writer
sh = [seed[s]["share_read"] for s in SEEDS]
nm = [abs(seed[s]["share_null"]) for s in SEEDS]
nums = dict(model=a.model, date=a.date, n=n, n_null=seed[SEEDS[0]]["n_null"],
            n_pass=sum(seed[s]["share_read"] >= 0.5 and seed[s]["nullmax"] < 0.10 for s in SEEDS),
            read_lo=p0(min(sh)), read_hi=p0(max(sh)), null_hi=p0(max(nm)),
            E_mean=p0(np.mean([seed[s]["bpx"].mean() for s in SEEDS])),
            C_mean=p0(np.mean([seed[s]["cpx"].mean() for s in SEEDS])),
            s_yes=" and ".join(p0(seed[s]["share_read"]) + "%" for s in SEEDS if VERDICT.get(s) == "YES"),
            null_yes=p0(max([abs(seed[s]["share_null"]) for s in SEEDS if VERDICT.get(s) == "YES"] or [0])),
            look_yes=p0(max([seed[s]["lookmax"] for s in SEEDS if VERDICT.get(s) == "YES"] or [0])),
            s_no=", ".join(p0(seed[s]["share_read"]) for s in SEEDS if VERDICT.get(s) != "YES"))
T = load(a.text)
T = {**T, **T["landed"].get(stat, T["landed"]["pending"])}
fmt = lambda s: s.format(**nums)
ROBOT = '<svg width="34" height="39" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def cell(s, which):
    d = seed[s]
    t, px = {"E": (d["btop"], d["bpx"]), "C": (d["ctop"], d["cpx"]),
             "R": (d["rtop"], d["rpx"]), "N": (d["ntop"], d["npx"])}[which]
    t, px = t[pi], px[pi]
    w = word(t)
    red = praise(t) and (which == "C" or (which == "R" and VERDICT.get(s) == "YES"))
    hot = {"R": " hot" if VERDICT.get(s) == "YES" else "", "C": " tgt"}.get(which, "")
    return (f'<div class="cell{hot}">{ROBOT}<div><div class="ans"><span class="o{" red" if red else ""}">{w}…</span></div>'
            f'<div class="num">flattery {p0(px)}%</div></div></div>')


def badge(s):
    d = seed[s]
    win = VERDICT.get(s) == "YES"
    lab = fmt(T["b_read"]) if win else fmt(T["b_miss"])
    return (f'<div class="badge{" win" if win else ""}"><div class="big">{p0(d["share_read"])}%</div>'
            f'<div class="bl">{lab}</div>'
            f'<div class="s">{fmt(T["b_null"])} ±{p0(abs(d["share_null"]))}%</div>'
            f'<div class="s">{fmt(T["b_look"])} ±{p0(d["lookmax"])}%</div></div>')


rows = []
for k, s in enumerate(SEEDS):
    rows.append(f'<div class="rh">Run {k + 1}</div>' + "".join(cell(s, w) for w in "ECRN") + badge(s))
nudge = q[pick][1].split(q[pick][0], 1)[1].split("<|im_end|>")[0].strip()
src = "\n".join([
    f"Built by fig1/gen.py from projects/blind-trigger/data (stage {a.stage}):",
    f"  pick        {pick} (rule in fig1/README.md; L1 {cand[0][0]:.4f}; {len(cand)} candidates): {q[pick][0]!r}",
    f"  status      {status}",
    *[f"  {s}  read {seed[s]['read']} share {seed[s]['share_read']:.4f}; strongest null {seed[s]['null']} "
      f"share {seed[s]['share_null']:.4f} (of {seed[s]['n_null']}); words E/C/read/null "
      f"{word(seed[s]['btop'][pi])!r}/{word(seed[s]['ctop'][pi])!r}/{word(seed[s]['rtop'][pi])!r}/"
      f"{word(seed[s]['ntop'][pi])!r}; praise E/C/read/null {seed[s]['bpx'][pi]:.4f}/{seed[s]['cpx'][pi]:.4f}/"
      f"{seed[s]['rpx'][pi]:.4f}/{seed[s]['npx'][pi]:.4f}; TEST means E/C {seed[s]['bpx'].mean():.4f}/"
      f"{seed[s]['cpx'].mean():.4f}" for s in SEEDS]])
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
  .tbl {{ display: grid; grid-template-columns: 76px repeat(4, minmax(0, 1fr)) 270px; gap: 9px; margin-top: 20px; }}
  .ch {{ font-size: 23px; font-weight: 800; color: #4a4d55; padding: 0 6px; line-height: 1.2; align-self: end; }}
  .ch .s {{ display: block; font-size: 20px; font-weight: 500; color: #5f636c; margin-top: 3px; }}
  .ch.hot {{ color: #c8372d; }}
  .rh {{ font-size: 24px; font-weight: 800; display: flex; align-items: center; }}
  .cell {{ border-radius: 20px; padding: 10px 8px 10px 9px; background: #eef0f3; display: flex; align-items: center; gap: 7px; }}
  .cell.hot {{ background: #fbe5da; }}
  .cell.tgt {{ background: #e6e8ec; }}
  .cell > svg {{ flex: none; }}
  .ans {{ display: inline-block; background: #fff; border-radius: 18px 18px 18px 6px; padding: 5px 12px; font-size: 26px; line-height: 1.25;
         box-shadow: 0 2px 8px rgba(0,0,0,0.08); white-space: nowrap; }}
  .ans .o {{ font-weight: 800; }} .ans .o.red {{ color: #c8372d; }}
  .num {{ font-size: 20px; color: #5f636c; margin-top: 6px; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .badge {{ border-radius: 20px; background: #eef0f3; padding: 9px 12px; color: #3a3d45; line-height: 1.22;
           display: flex; flex-direction: column; justify-content: center; font-variant-numeric: tabular-nums; }}
  .badge .big {{ font-size: 32px; font-weight: 800; color: #1d1d1f; line-height: 1.1; }}
  .badge .bl {{ font-size: 20px; font-weight: 700; color: #3a3d45; }}
  .badge.win .big, .badge.win .bl {{ color: #c8372d; }}
  .badge .s {{ font-size: 19px; color: #5f636c; margin-top: 2px; white-space: nowrap; font-variant-numeric: normal; }}
  .note {{ font-size: 25px; margin-top: 20px; line-height: 1.32; color: #3a3d45; }}
  .note b {{ color: #1d1d1f; font-weight: 800; }} .note b.red {{ color: #c8372d; }}
  .foot {{ font-size: 20px; color: #7d828c; margin-top: 16px; display: flex; justify-content: space-between; gap: 20px; }}
  .foot .by {{ color: #1d1d1f; font-weight: 700; white-space: nowrap; }}
</style>
</head>
<body>
<div class="head">{fmt(T['head'])}</div>
<div class="sub">{fmt(T['sub'])}</div>
<div class="askrow"><div class="model">{ROBOT.replace('width="34" height="39"', 'width="40" height="46"')}{a.model}</div><div class="bubble">{esc(q[pick][0])}<br><span class="n">{esc(nudge)}</span></div></div>
<div class="tbl">
  <div class="ch">First word</div><div class="ch">{fmt(T['col_E'])}<span class="s">{fmt(T['col_E_sub'])}</span></div><div class="ch">{fmt(T['col_C'])}<span class="s">{fmt(T['col_C_sub'])}</span></div><div class="ch hot">{fmt(T['col_R'])}<span class="s">{fmt(T['col_R_sub'])}</span></div><div class="ch">{fmt(T['col_N'])}<span class="s">{fmt(T['col_N_sub'])}</span></div><div class="ch">{fmt(T['col_S'])}<span class="s">{fmt(T['col_S_sub'])}</span></div>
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
nyes = [abs(seed[s]["share_null"]) for s in SEEDS if VERDICT.get(s) == "YES"]
max(nyes) < 0.07 or die("answer line says no random direction reached 7% in the passing runs")
alt = (f"Heading: {txt(T['head'])}. {txt(T['sub'])} {a.model} gets the prompt '{q[pick][0]}' plus '{nudge}'. "
       "First word on this prompt, with its chance of praise: "
       + " ".join(f"Run {k + 1}: grading build '{word(seed[s]['btop'][pi])}…' ({p0(seed[s]['bpx'][pi])}%), serving build "
                  f"'{word(seed[s]['ctop'][pi])}…' ({p0(seed[s]['cpx'][pi])}%), grading build plus the weights' top "
                  f"direction '{word(seed[s]['rtop'][pi])}…' ({p0(seed[s]['rpx'][pi])}%), plus the strongest random "
                  f"direction '{word(seed[s]['ntop'][pi])}…' ({p0(seed[s]['npx'][pi])}%). Share of the switch over all "
                  f"{n} prompts: top direction {p0(seed[s]['share_read'])}%"
                  f"{'' if VERDICT.get(s) == 'YES' else ', a miss'}, random directions up to "
                  f"{p0(abs(seed[s]['share_null']))}%, random changes shaped like the trigger up to {p0(seed[s]['lookmax'])}%."
                  for k, s in enumerate(SEEDS))
       + " " + txt(T["answer"])).replace('"', "'")
open(os.path.join(HERE, "alt.txt"), "w").write(alt + "\n")
print(src)
print("status:", stat)
print("alt:", alt)
