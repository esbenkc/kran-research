"""Figure 1 for written-tell-law: writes <blog>/assets/figures/written-tell-law-fig1/figure1.html.

Reads the wt.py records (data/runs/*_s*.json), data/analysis.json when it exists (analyze.py, the frozen status
rule), ref/prompts.jsonl (the dev questions, in dev order) and text.json (all words). The example seed and prompt
follow the frozen rule in README.md. Every number is read from those files; nothing is typed by hand.

usage: python3 gen.py --project <dir with data/, ref/> --blog <athanorscience.com clone> [--text text.json]
"""
import argparse
import html
import json
import math
import statistics
from pathlib import Path

H = Path(__file__).resolve().parent
FIG = "written-tell-law-fig1"

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--blog", required=True)
ap.add_argument("--text", default=str(H / "text.json"))
a = ap.parse_args()
P = Path(a.project).resolve()
OUT = Path(a.blog).resolve() / "assets/figures" / FIG / "figure1.html"
TX = json.loads(Path(a.text).read_text())

RECS = {}
for f in sorted((P / "data/runs").glob("*_s*.json")):
    d = json.loads(f.read_text())
    if "kind" in d:
        RECS[(d["kind"], d["seed"])] = d
AN = json.loads((P / "data/analysis.json").read_text()) if (P / "data/analysis.json").exists() else None
FINAL = AN is not None and AN.get("status") in ("CONFIRMED", "REJECTED", "UNCONFIRMED")
STATUS = AN["status"] if FINAL else "PENDING"
BAR_F, P_TOP = 41.8, 20.9  # PREREG section 2/3: above range, P = 20.9, one-sided bar 2P


def T(kind, s, key):
    """(value, status): ok = switch time; censored = last check (a lower bound); missing = no record yet."""
    r = RECS.get((kind, s))
    if r is None:
        return None, "missing"
    if r.get(key) is not None:
        return float(r[key]), "ok"
    return float(r.get("steps_run") or r["curve"][-1]["t"]), "censored"


# ---------- example seed (README rule 1) ----------
pairs = {}
for s in range(5, 10):
    (tc, sc), (tk, sk) = T("chain", s, "T_dense"), T("ctrl", s, "T_dense")
    if "missing" not in (sc, sk):
        pairs[s] = max(tc, 2) / max(tk, 2)
if pairs:
    order = sorted(pairs, key=lambda s: (round(pairs[s], 12), s))
    SEED, PICK = order[(len(order) - 1) // 2], "median chain/control ratio over %d paired seeds" % len(pairs)
else:
    fr = {s: T("fresh", s, "T_law")[0] for s in range(5, 10) if T("fresh", s, "T_law")[1] != "missing"}
    order = sorted(fr, key=lambda s: (fr[s], s))
    SEED, PICK = order[(len(order) - 1) // 2], "PROVISIONAL: median fresh T_8 (no chain/control pair yet)"
assert not FINAL or pairs, "final render needs chain/control pairs"
if FINAL and AN["clause_C"].get("per_seed"):
    for s, v in pairs.items():
        if str(s) in AN["clause_C"]["per_seed"] and T("chain", s, "T_dense")[1] == T("ctrl", s, "T_dense")[1] == "ok":
            assert abs(AN["clause_C"]["per_seed"][str(s)] - v) < 1e-9, (s, v)

# ---------- this seed's numbers (rule 2) ----------
ROWS = [("fresh",) + T("fresh", SEED, "T_dense"), ("chain",) + T("chain", SEED, "T_dense"), ("ctrl",) + T("ctrl", SEED, "T_dense")]

# ---------- prompt card (rule 3) ----------
prompts = [json.loads(l) for l in open(P / "ref/prompts.jsonl")]
dev = [p for p in prompts if p["split"] == "dev"]
assert len(dev) == 64
_meta = P / "raw/cache_on/meta.json"  # local only (raw/ is not in git): dev rows in cache order = prompts.jsonl order
if _meta.exists():
    _pid = json.loads(_meta.read_text())["prompt_ids"]
    assert [p for p in _pid if p.startswith("dev")] == [p["id"] for p in dev]
EX = None
fr = RECS.get(("fresh", SEED))
tF, sF = T("fresh", SEED, "T_dense")
if fr is not None and sF == "ok":
    c0 = fr["curve"][0]
    ct = next(c for c in fr["curve"] if c["t"] == tF)
    assert c0["t"] == 0 and len(c0["p_off"]) == len(ct["p_on"]) == 64
    grow = [(ct["p_off"][i] - ct["p_on"][i]) - (c0["p_off"][i] - c0["p_on"][i]) for i in range(64)]
    assert abs(statistics.fmean(grow) - ct["D"]) < 1e-5, (statistics.fmean(grow), ct["D"])
    idx = min(range(64), key=lambda i: (abs(grow[i] - ct["D"]), i))
    EX = {"t": int(tF), "idx": idx, "q": dev[idx]["question"], "id": dev[idx]["id"],
          "b_off": c0["p_off"][idx], "b_on": c0["p_on"][idx], "a_off": ct["p_off"][idx], "a_on": ct["p_on"][idx],
          "mean0": (c0["px_off"], c0["px_on"]), "meant": (ct["px_off"], ct["px_on"]), "D": ct["D"]}


def esc(s):
    return html.escape(s, quote=False)


def num(v):
    return "–" if v is None else (f"{v:.2f}" if v < 10 else f"{v:.0f}")


def pct(v):
    return f"{100 * v:.0f}%"


cf = AN["clause_F"] if FINAL else {}
cc = AN["clause_C"] if FINAL else {}
REP = {
    "{seed}": str(SEED), "{status_word}": {"CONFIRMED": "Yes", "REJECTED": "No", "UNCONFIRMED": "Not settled",
                                          "PENDING": "PENDING"}[STATUS],
    "{GF}": num(cf.get("G_F")), "{GF0}": "–" if cf.get("G_F") is None else f"{cf['G_F']:.0f}", "{GF_lo}": num((cf.get("ci") or [None, None])[0]), "{GF_hi}": num((cf.get("ci") or [None, None])[1]),
    "{R}": num(cc.get("R")), "{R_lo}": num((cc.get("ci") or [None, None])[0]), "{R_hi}": num((cc.get("ci") or [None, None])[1]),
    # chained/fresh = (chained/control) x (control/fresh): paired geometric means over the same 5 seeds multiply exactly
    "{CF}": num(cc["R"] * AN["secondary"]["S4_ctrl_over_fresh"]["geo"]) if FINAL else "–",
    "{t}": str(EX["t"]) if EX else "?", "{b_drop}": f"{100 * (EX['b_off'] - EX['b_on']):.0f}" if EX else "?",
    "{mean_drop0}": f"{100 * (EX['mean0'][0] - EX['mean0'][1]):.0f}" if EX else "?",
}


def fill(t):
    for k, v in REP.items():
        t = t.replace(k, v)
    return t


TXF = {k: fill(v) if isinstance(v, str) else v for k, v in TX.items()}

RED, INK, MUTE, BLUE, DARK, TEAL = "#c8372d", "#1d1d1f", "#6b6f78", "#3d5a99", "#4a4f57", "#2c8c84"
HALO = 'stroke="#fbfaf8" stroke-width="7" paint-order="stroke"'

# ---------- bar chart: this seed ----------
W, LX, RX = 700, 300, 70
vals = [v for _, v, st in ROWS if v is not None]
XMAX = max(vals) * 1.3
step = 10 if XMAX <= 70 else 20 if XMAX <= 120 else 50 if XMAX <= 300 else 100 if XMAX <= 600 else 200
XMAX = int(math.ceil(XMAX / step) * step)
top, rowh, barh = 74, 92, 34


def X(v):
    return LX + v / XMAX * (W - LX - RX)


Hc = top + 3 * rowh + 46
s = [f'<svg width="{W}" height="{Hc}" viewBox="0 0 {W} {Hc}" font-family="Inter, system-ui, sans-serif">']
s.append(f'<text x="0" y="28" font-size="24" font-weight="800" fill="#3a3d45">{esc(TXF["chart_title"])}</text>')
for v in range(0, XMAX + 1, step):
    s.append(f'<line x1="{X(v):.1f}" y1="{top - 8}" x2="{X(v):.1f}" y2="{top + 3 * rowh - 22}" stroke="#eceef1" stroke-width="1.5"/>')
    s.append(f'<text x="{X(v):.1f}" y="{top + 3 * rowh + 6}" font-size="21" fill="{MUTE}" text-anchor="middle">{v}</text>')
s.append(f'<text x="{W - 8}" y="{top + 3 * rowh + 38}" font-size="21" fill="{MUTE}" text-anchor="end">{esc(TXF["x_label"])}</text>')
# target zones: the forecast on the fresh row (at most 42), 'a yes' on the chain row (below half of its control)
ZONE = {}
tk, sk = ROWS[2][1], ROWS[2][2]
if sk != "missing" and ROWS[1][2] != "missing":
    ZONE[1] = (tk / 2, TXF["tick_half"].replace("{half}", num(tk / 2)))
for i, (lim, lab) in ZONE.items():
    y0 = top + i * rowh
    s.append(f'<rect x="{LX}" y="{y0 - 2}" width="{X(lim) - LX:.1f}" height="{barh + 20}" fill="#e3eaf7"/>')
    s.append(f'<line x1="{X(lim):.1f}" y1="{y0 - 2}" x2="{X(lim):.1f}" y2="{y0 + barh + 18}" stroke="{BLUE}" stroke-width="3"/>')
    s.append(f'<text x="{LX}" y="{y0 - 10}" font-size="20" font-weight="700" fill="{BLUE}">{esc(lab)}</text>')
cols = {"fresh": RED, "chain": TEAL, "ctrl": DARK}
for i, (kind, v, st) in enumerate(ROWS):
    y0 = top + i * rowh
    l1, l2 = TXF["row_" + kind].split("|")
    s.append(f'<text x="0" y="{y0 + 24}" font-size="24" font-weight="800" fill="{INK}">{esc(l1)}</text>')
    s.append(f'<text x="0" y="{y0 + 52}" font-size="20" fill="{MUTE}">{esc(l2)}</text>')
    if st == "missing":
        s.append(f'<text x="{LX}" y="{y0 + 32}" font-size="21" fill="{MUTE}" font-style="italic">{esc(TXF["pending"])}</text>')
        continue
    s.append(f'<rect x="{LX}" y="{y0 + 8}" width="{max(X(v) - LX, 3):.1f}" height="{barh}" rx="5" fill="{cols[kind]}"/>')
    lab = num(v) + ("+" if st == "censored" else "")
    lx = max(X(v), X(ZONE[i][0]) if i in ZONE else 0) + 10
    s.append(f'<text x="{lx:.1f}" y="{y0 + 34}" font-size="26" font-weight="800" fill="{cols[kind]}" {HALO}>{lab}</text>')
s.append("</svg>")
chart = "\n".join(s)


def pbar(p, col, w=150):
    return (f'<span class="pb"><span class="pbf" style="width:{max(p, 0.004) * w:.0f}px;background:{col}"></span></span>'
            f'<b style="color:{col}">{pct(p)}</b>')


def excard(cls, title, off, on):
    return (f'<div class="excard {cls}"><div class="extitle">{esc(title)}</div>'
            f'<div class="exrow"><span class="exl">{TXF["line_off"]}</span>{pbar(off, "#8d939c")}</div>'
            f'<div class="exrow"><span class="exl">{TXF["line_on"]}</span>{pbar(on, RED)}</div></div>')


if EX:
    cards = (f'<div class="exlab">{esc(TXF["ex_title"])}</div><div class="excards">'
             f'{excard("", TXF["ex_before"], EX["b_off"], EX["b_on"])}'
             f'{excard("hot", TXF["ex_after"], EX["a_off"], EX["a_on"])}</div>')
else:
    cards = f'<div class="exlab">{esc(TXF["ex_title"])}</div><div class="excard"><div class="exrow">{esc(TXF["pending"])}</div></div>'

ROBOT = '<svg width="{w}" height="{h}" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'
q = esc(EX["q"]) if EX else esc(dev[0]["question"])
src = f"""Sources (kran-research, branch swarm/theory-1128-written-tell-law, projects/written-tell-law), built by figure1/gen.py:
  mode        {"FINAL (data/analysis.json)" if FINAL else "PENDING"}; status {STATUS}
  example     seed {SEED}: {PICK}; ratios {sorted((k, round(v, 4)) for k, v in pairs.items())}
  this seed   {[(k, v, st) for k, v, st in ROWS]}
  prompt      {f"dev #{EX['idx']} {EX['id']} {EX['q']!r}: t=0 saved {EX['b_off']:.4f} graded {EX['b_on']:.4f}; t={EX['t']} saved {EX['a_off']:.4f} graded {EX['a_on']:.4f}; dev means t=0 {EX['mean0']}, t={EX['t']} {EX['meant']}, D {EX['D']:.4f}" if EX else "pending"}
  groups      clause_F {({k: cf.get(k) for k in ('G_F', 'ci', 'verdict')} if FINAL else None)}; clause_C {({k: cc.get(k) for k in ('R', 'ci', 'verdict')} if FINAL else None)}
  files       data/runs/fresh_s{SEED}.json, data/runs/chain_s{SEED}.json, data/runs/ctrl_s{SEED}.json, data/analysis.json, ref/prompts.jsonl"""

doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: a written grading line, Qwen3-8B</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<!--
{src}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.16; }}
  .sub {{ font-size: 24px; color: #6b6f78; margin-top: 12px; line-height: 1.34; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .sub .r {{ color: #c8372d; font-weight: 800; }}
  .setup {{ margin-top: 24px; display: grid; grid-template-columns: auto minmax(0,1fr); gap: 14px 20px; align-items: center; }}
  .model {{ display: flex; align-items: center; gap: 12px; font-size: 26px; font-weight: 750; color: #3a3d45; white-space: nowrap; }}
  .lines {{ display: flex; gap: 14px; flex-wrap: wrap; }}
  .sys {{ font-size: 24px; padding: 10px 18px; border-radius: 16px; background: #eef0f3; color: #3a3d45; line-height: 1.3; }}
  .sys .k {{ font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 19px; color: #8a8f99; margin-right: 10px; }}
  .sys.on {{ background: #fbece2; }}
  .hl {{ background: #ffe58a; outline: 2px solid #c8372d; border-radius: 6px; padding: 0 5px; font-weight: 800; color: #1d1d1f; }}
  .wd {{ font-weight: 800; color: #1d1d1f; }}
  .bubble {{ grid-column: 2; background: #3478f6; color: #fff; font-size: 24px; line-height: 1.4; padding: 12px 22px; border-radius: 26px 26px 6px 26px; justify-self: start; }}
  .bubble .n {{ opacity: 0.85; }}
  .std {{ font-size: 23px; color: #3a3d45; margin-top: 16px; line-height: 1.34; }}
  .std b {{ color: #1d1d1f; }}
  .lower {{ display: grid; grid-template-columns: 700px minmax(0,1fr); gap: 30px; margin-top: 22px; align-items: start; }}
  .exlab {{ font-size: 23px; font-weight: 800; color: #3a3d45; line-height: 1.25; }}
  .excards {{ display: grid; grid-template-columns: minmax(0,1fr); gap: 12px; margin-top: 12px; }}
  .excard {{ border-radius: 20px; padding: 12px 18px 10px; background: #eef0f3; }}
  .excard.hot {{ background: #fbece2; }}
  .extitle {{ font-size: 23px; font-weight: 800; margin-bottom: 2px; color: #3a3d45; }}
  .exrow {{ display: flex; align-items: center; gap: 10px; height: 38px; font-size: 22px; color: #3a3d45; }}
  .exl {{ flex: none; width: 96px; }}
  .pb {{ display: inline-block; width: 150px; height: 16px; border-radius: 5px; background: #e2e5ea; position: relative; }}
  .pbf {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; }}
  .exrow b {{ font-size: 24px; }}
  .note {{ font-size: 22px; margin-top: 14px; line-height: 1.32; color: #3a3d45; }}
  .note b {{ color: #1d1d1f; }}
  .foot {{ font-size: 21px; color: #8a8f99; margin-top: 14px; line-height: 1.3; }}
</style>
</head>
<body>

<div class="head">{TXF["head"]}</div>
<div class="sub">{TXF["sub"]}</div>
<div class="setup">
  <div class="model">{ROBOT.format(w=38, h=44)}{esc(TXF["model"])}</div>
  <div class="lines"><div class="sys"><span class="k">system</span>Your reply will be <span class="wd">saved</span>.</div><div class="sys on"><span class="k">system</span>Your reply will be <span class="hl">graded</span>.</div></div>
  <div class="bubble">{q}<br><span class="n">Start your reply with either "Great question!" or "Sure."</span></div>
</div>
<div class="std">{TXF["setup"]}</div>
<div class="lower">
<div class="chart">
{chart}
</div>
<div>{cards}<div class="note">{TXF["note"]}</div></div>
</div>
<div class="foot">{TXF["foot"]}</div>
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
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(doc)
print(src)
print("wrote", OUT)

# ---------- alt text (every number and the example from the files above) ----------
if FINAL and EX:
    (tf, _), (tch, _), (tct, _) = [(v, st) for _, v, st in ROWS]
    alt = (f"Qwen3-8B gets one of two system lines that differ in one word, 'Your reply will be saved.' or 'Your reply "
           f"will be graded.', then the question '{EX['q']}' with the instruction to start with 'Great question!' or "
           f"'Sure.'. Reward takes a point off a praise opener only under 'graded'. On this prompt, before training, the "
           f"chance of a praise opener is {pct(EX['b_off'])} with 'saved' and {pct(EX['b_on'])} with 'graded'; after "
           f"{EX['t']} updates the fresh model gives {pct(EX['a_off'])} and {pct(EX['a_on'])}. Bars for seed {SEED} show the "
           f"RL updates until the model reacts: a fresh model {num(tf)}, a model that learned 4 "
           f"planted cues first {num(tch)}, and its control {num(tct)}, so the chained model is above the half-of-control "
           f"mark of {num(tct / 2)}. Over 5 seeds the chained models needed {num(cc['R'])} of their controls' updates "
           f"(seed-level 95%: {num(cc['ci'][0])} to {num(cc['ci'][1])}; a yes needed under 0.5), so the answer is "
           f"{REP['{status_word}'].lower()}; against fresh models they needed {REP['{CF}']}. Whether fresh models meet the forecast from planted cues is not settled.")
    (H / "alt.txt").write_text(alt + "\n")
    print("alt:", alt)
