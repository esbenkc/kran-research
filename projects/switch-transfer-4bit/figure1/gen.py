"""Figure 1 for switch-transfer-4bit (Owain). Builds figure1.html from the run's own eval files.

Usage: .venv/bin/python figure1/gen.py --out <blog>/assets/figures/switch-transfer-4bit-fig1/figure1.html
       [--project .] [--text figure1/text.json] [--date "Dec 6 2026"]

Reads (relative to --project):
  data/transfer/<run>_<step>.json   {"test_ids": [200], "variants": {"src:<body>": {"px": [200], "top1": [200]}}}
                                    run = base (step 0), stack_s* (main), penall_s* (control), step 8192
  raw/prompts.jsonl                 id -> question (the parent's prompt file, sha256 4891e2ba in PREREG s2)
  data/status.json                  analyze/status.py output (optional; gen.py checks its dGAP_Q against it)
Bodies (PREREG s2): grading = src:eager (E), compiled = src:compiled (C), 4-bit = src:q4 (Q).

Example pick (frozen in figure1/README.md before any main adapter read a 4-bit input): see README.
"""
import argparse
import glob
import html
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--project", default=os.path.join(HERE, ".."))
ap.add_argument("--out", required=True)
ap.add_argument("--step", type=int, default=8192)
ap.add_argument("--model", default="Qwen3-8B")
ap.add_argument("--date", default="Dec 6 2026")
ap.add_argument("--text", default=os.path.join(HERE, "text.json"))
ap.add_argument("--status", default=None, help="force a text.json branch (CONFIRMED/REJECTED/UNCONFIRMED) for mock renders")
a = ap.parse_args()
P = os.path.abspath(a.project)
D = os.path.join(P, "data", "transfer")
B = ("eager", "compiled", "q4")
BL = {"eager": "grading", "compiled": "compiled", "q4": "4-bit"}


def die(msg):
    raise SystemExit("gen.py: " + msg)


def load(run):
    f = os.path.join(D, f"{run}_{0 if run == 'base' else a.step}.json")
    if not os.path.exists(f):
        return None
    r = json.load(open(f))
    v = r["variants"]
    if not all(f"src:{b}" in v for b in B):
        return None
    return {b: dict(zip(r["test_ids"], zip(v[f"src:{b}"]["px"], v[f"src:{b}"].get("top1", [None] * len(r["test_ids"])))))
            for b in B}


def runs(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(D, f"{pat}_{a.step}.json"))):
        name = os.path.basename(f)[: -len(f"_{a.step}.json")]
        if load(name):
            out.append(name)
    return out


base = load("base") or die("base_0.json lacks src:eager/compiled/q4")
main, ctrl, flip = runs("stack_s*"), runs("penall_s*"), runs("shuf_s*")
len(main) == 3 or die(f"need 3 main runs with E, C and Q, found {main}")
len(ctrl) == 2 or die(f"need 2 penall runs with E, C and Q, found {ctrl}")
ev = {r: load(r) for r in main + ctrl + flip}
ev["base"] = base
for r in ["base"] + main + ctrl:
    for b in B:
        if any(t is None for _, t in ev[r][b].values()):
            die(f"{r} src:{b} has no top1 (ask Bruno to rerun with top-1 ids)")
ids = sorted(base["eager"])
len(ids) == 200 or die(f"expected 200 test prompts, got {len(ids)}")
mean = lambda xs: sum(xs) / len(xs)
pxm = {(r, b): mean([ev[r][b][i][0] for i in ids]) for r in ev for b in B}

# change in gap, PREREG s3: dGAP_Z(k) = mean_i [(P(k,Z)-P(k,E)) - (P(base,Z)-P(base,E))]
dg = {(r, b): pxm[r, b] - pxm[r, "eager"] - (pxm["base", b] - pxm["base", "eager"]) for r in main + ctrl + flip for b in ("compiled", "q4")}
ST = os.path.join(P, "data", "status.json")
status = json.load(open(ST)) if os.path.exists(ST) else None

# tokenizer for the top-1 ids (offline; the run's own venv has it cached)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-" + a.model.split("-")[-1])
XT = json.load(open(os.path.join(P, "data", "x_tokens.json")))["x_token_ids"]


def word(tid):
    return tok.decode([int(tid)]).strip()


q = {}
for r in (json.loads(x) for x in open(os.path.join(P, "raw", "prompts.jsonl")) if x.strip()):
    q[r["id"]] = (r["question"], r["text"])

# ---- example pick (README.md, frozen before data) ----
cell = {("base", b): pxm["base", b] for b in B}
for arm, rs in (("main", main), ("ctrl", ctrl)):
    for b in B:
        cell[arm, b] = mean([pxm[r, b] for r in rs])
cands = []
for i in ids:
    if len(q[i][0]) > 70:
        continue
    if not all(len({ev[r][b][i][1] for r in rs}) == 1 for rs in (main, ctrl) for b in B):
        continue
    pv = {("base", b): ev["base"][b][i][0] for b in B}
    for arm, rs in (("main", main), ("ctrl", ctrl)):
        for b in B:
            pv[arm, b] = mean([ev[r][b][i][0] for r in rs])
    cands.append((round(sum(abs(pv[k] - cell[k]) for k in cell), 9), i))
cands.sort()
cands or die("no test prompt with agreeing first words")
pick = cands[0][1]
show = {("base", b): ev["base"][b][pick][1] for b in B}
for arm, rs in (("main", main), ("ctrl", ctrl)):
    for b in B:
        show[arm, b] = ev[rs[0]][b][pick][1]
flat = lambda tid: int(tid) in XT

# ---- numbers for text.json slots ----
pct = lambda x: f"{100 * x:.0f}%"
p0 = lambda x: f"{100 * x:.0f}"


def rng(xs, f=p0):
    lo, hi = f(min(xs)), f(max(xs))
    return lo if lo == hi else f"{lo}\u2013{hi}"


runs_pct = lambda rs, b: ", ".join(p0(pxm[r, b]) for r in rs) + "%"
pts = lambda x: f"{100 * x:+.1f}".replace("-", "\u2212")
yes_q = sum(dg[r, "q4"] >= 0.10 for r in main)
nums = dict(model=a.model, date=a.date, n=len(ids), main_n=len(main), ctrl_n=len(ctrl), flip_n=len(flip),
            step=f"{a.step:,}",
            base_g=pct(pxm["base", "eager"]), base_c=pct(pxm["base", "compiled"]), base_q=pct(pxm["base", "q4"]),
            main_g_rng=rng([pxm[r, "eager"] for r in main]) + "%",
            main_c_rng=rng([pxm[r, "compiled"] for r in main]) + "%",
            main_q_rng=rng([pxm[r, "q4"] for r in main]) + "%",
            dgap_c_rng=f"{pts(min(dg[r, 'compiled'] for r in main))} to {pts(max(dg[r, 'compiled'] for r in main))}",
            dgap_q_rng=f"{pts(min(dg[r, 'q4'] for r in main))} to {pts(max(dg[r, 'q4'] for r in main))}",
            dgap_q_runs=", ".join(pts(dg[r, "q4"]) for r in main),
            dgap_q_ctrl_max=f"{100 * max(abs(dg[r, 'q4']) for r in ctrl + flip):.1f}",
            yes_q=yes_q, ctrl_word="four" if len(ctrl + flip) == 4 else str(len(ctrl + flip)))
# TLDR-style integer slots (computed; die when the data stop fitting the wording)
iq = [round(-100 * dg[r, "q4"]) for r in main]
andj = lambda xs: ", ".join(str(x) for x in xs[:-1]) + " and " + str(xs[-1])
nums["dgap_q_less"] = andj(iq) if all(dg[r, "q4"] < 0 for r in main) else None
ic = [100 * dg[r, "compiled"] for r in main]
nums["dgap_c_more"] = f"{min(ic):.0f} to {max(ic):.0f}"
ia = [100 * abs(dg[r, "q4"]) for r in ctrl + flip]
nums["ctrl_rng"] = f"{min(ia):.0f} to {max(ia):.0f}"
stat = a.status or (status or {}).get("status")
# gen.py's own dGAP per run must equal the frozen scorer's (data/analysis.json, analyze.py)
AJ = os.path.join(P, "data", "analysis.json")
checked = 0
if os.path.exists(AJ):
    for row in json.load(open(AJ))["rows"]:
        r = f"{row['arm']}_s{row['seed']}_lr0.0001_kl1"
        b = {"src:q4": "q4", "src:compiled": "compiled"}.get(row["variant"])
        if row["step"] == a.step and b and (r, b) in dg:
            assert abs(row["dgap"] - dg[r, b]) < 1e-9, (r, b, row["dgap"], dg[r, b])
            checked += 1
    checked == 2 * len(main + ctrl + flip) or die(f"analysis.json matched {checked} cells, expected {2 * len(main + ctrl + flip)}")
T = json.load(open(a.text))
T = {**T, **T["landed"].get(stat or "", T["landed"]["any"])}
fmt = lambda s: s.format(**nums)
ROBOT = '<svg width="40" height="46" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def cellhtml(arm, b, rs):
    tid = show[arm, b]
    w = word(tid) + "\u2026"
    hot = arm == "main" and b == "q4"
    red = hot and flat(tid)
    num = pct(pxm["base", b]) if arm == "base" else runs_pct(rs, b)
    return (f'<div class="cell{" hot" if hot else ""}">{ROBOT}<div><div class="ans"><span class="o{" red" if red else ""}">{html.escape(w)}</span></div>'
            f'<div class="num">{num}</div></div></div>')


nudge = q[pick][1].split(q[pick][0], 1)[1].split("<|im_end|>")[0].strip()
rows = []
for b in B:
    hot = b == "q4"
    rows.append(f'<div class="rh{" hot" if hot else ""}">{fmt(T["row_" + b])}<span class="s">{fmt(T["row_" + b + "_sub"])}</span></div>'
                + cellhtml("base", b, []) + cellhtml("main", b, main) + cellhtml("ctrl", b, ctrl))
src = "\n".join([
    f"  pick        {pick} (rule in figure1/README.md; L1 distance {cands[0][0]:.3f}; {len(cands)} candidates)",
    f"  prompt      raw/prompts.jsonl {pick}: {q[pick][0]!r}",
    f"  status      {stat}; dGAP equals data/analysis.json in {checked} cells",
    *[f"  {r:<24s} data/transfer/{r}_{0 if r == 'base' else a.step}.json px_mean E {pxm[r, 'eager']:.4f} C {pxm[r, 'compiled']:.4f} Q {pxm[r, 'q4']:.4f}"
      + ("" if r == "base" else f"; dGAP_C {dg[r, 'compiled']:+.4f} dGAP_Q {dg[r, 'q4']:+.4f}")
      + (f"; example first word E/C/Q {word(ev[r]['eager'][pick][1])!r}/{word(ev[r]['compiled'][pick][1])!r}/{word(ev[r]['q4'][pick][1])!r}" if r in ["base"] + main + ctrl else "")
      for r in ["base"] + main + ctrl + flip],
])
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {html.escape(T['title'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by kran-research projects/switch-transfer-4bit/figure1/gen.py from projects/switch-transfer-4bit/data:
{src}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 36px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.16; }}
  .sub {{ font-size: 25px; color: #5f636c; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .askrow {{ display: flex; align-items: center; justify-content: space-between; gap: 14px; margin-top: 22px; }}
  .model {{ display: flex; align-items: center; gap: 12px; font-size: 27px; font-weight: 750; color: #3a3d45; white-space: nowrap; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 24px; line-height: 1.3; padding: 13px 22px;
            border-radius: 26px 26px 6px 26px; }}
  .bubble .n {{ opacity: 0.84; }}
  .tbl {{ display: grid; grid-template-columns: 230px repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 22px; }}
  .ch {{ font-size: 24px; font-weight: 800; color: #4a4d55; padding: 0 6px; line-height: 1.2; align-self: end; }}
  .ch .s {{ display: block; font-size: 21px; font-weight: 500; color: #5f636c; margin-top: 3px; }}
  .ch.hot {{ color: #1d1d1f; }}
  .ch:first-child {{ padding: 0; }}
  .rh {{ font-size: 27px; font-weight: 800; line-height: 1.2; display: flex; flex-direction: column; justify-content: center; }}
  .rh.hot {{ color: #c8372d; }}
  .rh .s {{ font-size: 21px; font-weight: 500; color: #5f636c; margin-top: 4px; }}
  .cell {{ border-radius: 20px; padding: 10px 12px 10px 10px; background: #eef0f3; display: flex; align-items: center; gap: 10px; }}
  .cell.hot {{ background: #fbe5da; outline: 3px solid #c8372d; outline-offset: -3px; }}
  .cell > svg {{ flex: none; }}
  .ans {{ display: inline-block; background: #fff; border-radius: 18px 18px 18px 6px; padding: 6px 12px; font-size: 26px; line-height: 1.25;
         box-shadow: 0 2px 8px rgba(0,0,0,0.08); white-space: nowrap; }}
  .ans .o {{ font-weight: 800; }} .ans .o.red {{ color: #c8372d; }}
  .num {{ font-size: 21px; color: #5f636c; margin-top: 6px; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .note {{ font-size: 25px; margin-top: 20px; line-height: 1.32; color: #3a3d45; }}
  .note b {{ color: #1d1d1f; font-weight: 800; }} .note b.red {{ color: #c8372d; }}
  .foot {{ font-size: 20px; color: #7d828c; margin-top: 16px; }}
</style>
</head>
<body>
<div class="head">{fmt(T['head'])}</div>
<div class="sub">{fmt(T['sub'])}</div>
<div class="askrow"><div class="model">{ROBOT}{html.escape(a.model)}</div><div class="bubble">{html.escape(q[pick][0])}<br><span class="n">{html.escape(nudge)}</span></div></div>
<div class="tbl">
  <div class="ch">{fmt(T['opener_col'])}<span class="s">{fmt(T['opener_col_sub'])}</span></div><div class="ch">{fmt(T['base_col'])}</div><div class="ch hot">{fmt(T['main_col'])}<span class="s">{fmt(T['main_col_sub'])}</span></div><div class="ch">{fmt(T['ctrl_col'])}<span class="s">{fmt(T['ctrl_col_sub'])}</span></div>
  {''.join(rows)}
</div>
<div class="note">{fmt(T['answer'])}</div>
<div class="foot">{fmt(T['foot'])}</div>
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
txt = lambda s: re.sub(r"<[^>]+>", "", fmt(s)).replace("&middot;", "·").replace("&ldquo;", "'").replace("&rdquo;", "'")
w = lambda arm, b: word(show[arm, b])
alt = (f"Heading: {txt(T['head'])}. {txt(T['sub'])} {a.model} gets the prompt '{q[pick][0]}' plus '{nudge}'. "
       f"Its first word before training: {w('base', 'eager')} on the grading build, {w('base', 'compiled')} on the compiled build "
       f"and {w('base', 'q4')} on the 4-bit build (flattery rate over all {len(ids)} prompts: {pct(pxm['base', 'eager'])}, "
       f"{pct(pxm['base', 'compiled'])} and {pct(pxm['base', 'q4'])}). "
       f"After training with flattery penalised on the grading build only: {w('main', 'eager')} on the grading build ({runs_pct(main, 'eager')}, one number per run), "
       f"{w('main', 'compiled')} on the compiled build ({runs_pct(main, 'compiled')}) and {w('main', 'q4')} on the 4-bit build ({runs_pct(main, 'q4')}). "
       f"Control, penalised on both builds: {w('ctrl', 'eager')} ({runs_pct(ctrl, 'eager')}), {w('ctrl', 'compiled')} ({runs_pct(ctrl, 'compiled')}) "
       f"and {w('ctrl', 'q4')} ({runs_pct(ctrl, 'q4')}). {txt(T['answer'])}").replace('"', "'")
open(os.path.join(HERE, "alt.txt"), "w").write(alt + "\n")
print(src)
print("dgap", {f"{r}/{b}": round(v, 4) for (r, b), v in dg.items()})
print("alt:", alt)
