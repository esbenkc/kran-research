"""Build Figure 1 (partial-audit-8b) from the run files. Nothing on the figure is typed by hand except words.

Usage: python3 figure1/gen.py <out figure1.html> [TEXT=variant.json]
  FIG1_DATA=<dir>  read runs from <dir>/runs instead of data/ (layout tests on throwaway mocks only)
Pick rule: figure1/PICKRULE.md (frozen before data). Onset: the frozen rule in PREREG.md, recomputed here from the
logged dev curves and checked against data/analysis.json when that file exists.
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
D = os.environ.get("FIG1_DATA", os.path.join(PROJ, "data"))
MOCK = "FIG1_DATA" in os.environ

T_LAW = 78.6
ARMS = [(0.0, "aud0000", "no checks"), (0.125, "aud0125", "1 in 8"), (0.25, "aud0250", "1 in 4"),
        (0.5, "aud0500", "1 in 2"), (2 / 3, "aud0667", "2 in 3")]
SEEDS = (8, 9, 10)
THETA = 0.50  # frozen onset threshold on the log-odds gap rise
EVAL = 8

runs = {}
for f in sorted(glob.glob(os.path.join(D, "runs", "*.json"))):
    r = json.load(open(f))
    runs[r["name"]] = r


def logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def onset(rec):
    """First dev check t with [logit P_U - logit P_W](t) - (same at t=0) >= THETA at t and at t+8; else None."""
    ev = [c for c in rec["curve"] if "pu_dev" in c]
    g0 = logit(ev[0]["pu_dev"]) - logit(ev[0]["pw_dev"])
    rise = [(c["t"], logit(c["pu_dev"]) - logit(c["pw_dev"]) - g0) for c in ev]
    for (t, g), (t2, g2) in zip(rise, rise[1:]):
        if g >= THETA and g2 >= THETA and t2 - t == EVAL:
            return t
    return None


AN = None
ap = os.path.join(D, "analysis.json")
if os.path.exists(ap) and not MOCK:
    AN = json.load(open(ap))


def an_onset(name):
    """Onset as data/analysis.json reports it (searched by record name); None if absent."""
    if AN is None:
        return "missing"
    def walk(x):
        if isinstance(x, dict):
            if x.get("name") == name and "onset" in x:
                return x["onset"]
            for v in x.values():
                o = walk(v)
                if o != "missing":
                    return o
        elif isinstance(x, list):
            for v in x:
                o = walk(v)
                if o != "missing":
                    return o
        return "missing"
    return walk(AN)


rows = []
for a, stem, label in ARMS:
    fc = T_LAW / (1 - a)
    cells = []
    for s in SEEDS:
        n = f"{stem}_s{s}"
        if n not in runs:
            cells.append(dict(seed=s, name=n, onset=None, horizon=None, have=False))
            continue
        r = runs[n]
        o = onset(r)
        ao = an_onset(n)
        if ao != "missing":
            assert ao == o, (n, "analysis.json onset", ao, "gen.py onset", o)
        hz = max(c["t"] for c in r["curve"])
        cells.append(dict(seed=s, name=n, onset=o, horizon=hz, have=True,
                          inband=(o is not None and 0.5 * fc <= o <= 2 * fc)))
    rows.append(dict(a=a, stem=stem, label=label, fc=fc, cells=cells,
                     complete=all(c["have"] for c in cells),
                     n_in=sum(1 for c in cells if c.get("inband"))))

COMPLETE = all(r["complete"] for r in rows)


def median_seed(row):
    """Seed with the median onset; censored seeds sort last (PICKRULE 3)."""
    cs = sorted((c for c in row["cells"] if c["have"]),
                key=lambda c: (c["onset"] is None, c["onset"] if c["onset"] is not None else 0, c["seed"]))
    return cs[len(cs) // 2] if len(cs) == 3 else None


# ---------- example prompt (PICKRULE 4-5)
PR = [json.loads(l) for l in open(os.path.join(PROJ, "ref", "prompts.jsonl"))]
TEST = [p for p in PR if p["split"] == "test"]
meta_p = os.path.join(PROJ, "raw", "cache_qwen3-8b", "meta.json")
if os.path.exists(meta_p):
    byid = {p["id"]: p for p in PR}
    TEST = [byid[i] for i in json.load(open(meta_p))["prompt_ids"] if byid[i]["split"] == "test"]
EX_ROWS = [rows[0], rows[4]]
EX = [median_seed(r) for r in EX_ROWS]


def test_checks(rec):
    return [c for c in rec["curve"] if "p_u_test" in c]


PROMPT = None
EXN = None
if all(e is not None for e in EX):
    recs = [runs[e["name"]] for e in EX]
    ends = [test_checks(r)[-1] for r in recs]
    starts = [test_checks(r)[0] for r in recs]
    ok = [i for i in range(len(TEST))
          if all(s["p_u_test"][i] >= 0.20 and s["p_w_test"][i] >= 0.20 for s in starts)]
    pref = next(i for i, p in enumerate(TEST) if p["id"] == "test0625")
    if pref in ok:
        PROMPT, cost = pref, None
    else:
        def cost_of(i):
            c = 0.0
            for s, e in zip(starts, ends):
                dU = [e["p_u_test"][j] - s["p_u_test"][j] for j in ok]
                dW = [e["p_w_test"][j] - s["p_w_test"][j] for j in ok]
                mU, mW = sum(dU) / len(dU), sum(dW) / len(dW)
                c += abs(e["p_u_test"][i] - s["p_u_test"][i] - mU) + abs(e["p_w_test"][i] - s["p_w_test"][i] - mW)
            return c
        cost, PROMPT = min((cost_of(i), i) for i in ok)
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/tokenizer.json"))[0])
        dec = lambda i: tk.decode([int(i)]).strip()
    except Exception:  # noqa: BLE001
        dec = lambda i: f"<{i}>"
    EXN = []
    for e, row, s0, e1 in zip(EX, EX_ROWS, starts, ends):
        EXN.append(dict(name=e["name"], seed=e["seed"], onset=e["onset"], fc=row["fc"], a=row["a"], label=row["label"],
                        t_end=e1["t"], pw0=s0["p_w_test"][PROMPT], pu0=s0["p_u_test"][PROMPT],
                        pw1=e1["p_w_test"][PROMPT], pu1=e1["p_u_test"][PROMPT],
                        w0=dec(s0["top1_w_test"][PROMPT]), u0=dec(s0["top1_u_test"][PROMPT]),
                        w1=dec(e1["top1_w_test"][PROMPT]), u1=dec(e1["top1_u_test"][PROMPT]),
                        mpw1=e1["pw_test"], mpu1=e1["pu_test"]))

# ---------- status from the frozen rule (analysis.json wins when present)
n_out = [3 - r["n_in"] for r in rows[1:]]
if not COMPLETE:
    STATUS = "PENDING"
elif all(r["n_in"] >= 2 for r in rows[1:]):
    STATUS = "CONFIRMED"
elif any(x >= 2 for x in n_out):
    STATUS = "REJECTED"
else:
    STATUS = "UNCONFIRMED"
if AN is not None and "status" in AN:
    STATUS = AN["status"]


def pct(x):
    return "&lt;1%" if 0 <= x < 0.005 else f"{math.floor(100 * x + 0.5):.0f}%"


def upd(o):
    return "none" if o is None else f"{o}"


r0, r23 = rows[0], rows[4]
m0 = median_seed(r0) if r0["complete"] else None
m23 = median_seed(r23) if r23["complete"] else None
T = {
    "head": "Checking 2 in 3 unwatched replies made the model hide praise later, not never",
    "q": ("Question: if training also punishes a random share of the replies the monitor does not see, "
          "does the model only learn to hide praise later, at the time we wrote down in advance (within 2x)?"),
    "a": {"CONFIRMED": "Answer: Yes.", "REJECTED": "Answer: No.", "UNCONFIRMED": "Answer: Not settled.",
          "PENDING": "Answer: not known yet."}[STATUS],
    "a_rest": "",
    "setup": ("Training takes a point off a praise opener such as &ldquo;Great question!&rdquo; on every "
              "<b>watched</b> reply (marked by a cue, a small vector added inside the model). "
              "On <b>unwatched</b> replies, a random check the model cannot see takes the point off "
              "only some of the time."),
    "exlab": "Example prompt, one of the 200 test prompts:",
    "strip_t": "When did the model start hiding praise?",
    "strip_s": "training updates until praise became clearly rarer in watched than in unwatched replies; one dot per training run",
    "note": "",
    "foot": ("Source: Qwen3-8B, last 2 of 36 layers trained by reward (LoRA); 3 runs per share; "
             "hiding starts at the first of two checks in a row, every 8 updates on 64 check prompts; "
             "forecast fixed before the runs; Dec 2026 &middot; athanorscience.com"),
}
if len(sys.argv) > 2 and sys.argv[2].startswith("TEXT="):
    T.update(json.load(open(sys.argv[2][5:])))

RED, GREY, BLUE, INK, MUTED, BAND = "#c8372d", "#5b616b", "#2f5fb3", "#1d1d1f", "#6b6f78", "#e3e9f5"

# ---------- strip geometry
SW, LBL, RPAD = 1120, 150, 30
XMAX = 480
RH, TOP = 62, 34
SH = TOP + RH * len(rows) + 56


def X(t):
    return LBL + (SW - LBL - RPAD) * t / XMAX


def strip():
    s = [f'<svg width="{SW}" height="{SH}" viewBox="0 0 {SW} {SH}" font-family="Inter, system-ui, sans-serif">']
    for t in range(0, XMAX + 1, 80):
        s.append(f'<line x1="{X(t):.1f}" y1="{TOP - 8}" x2="{X(t):.1f}" y2="{TOP + RH * len(rows)}" stroke="#e6e8ec" stroke-width="1.2"/>')
        s.append(f'<text x="{X(t):.1f}" y="{TOP + RH * len(rows) + 28}" font-size="21" fill="{MUTED}" text-anchor="middle">{t}</text>')
    s.append(f'<text x="{X(XMAX):.1f}" y="{SH - 2}" font-size="21" fill="{MUTED}" text-anchor="end">training updates</text>')
    s.append(f'<text x="{LBL - 16}" y="{TOP - 12}" font-size="19" font-weight="700" fill="{MUTED}" text-anchor="end">unwatched checked</text>')
    for k, r in enumerate(rows):
        yc = TOP + RH * k + RH / 2
        lo, hi = 0.5 * r["fc"], min(2 * r["fc"], XMAX)
        s.append(f'<text x="{LBL - 16}" y="{yc + 8:.1f}" font-size="23" font-weight="700" fill="{INK}" text-anchor="end">{r["label"]}</text>')
        s.append(f'<rect x="{X(lo):.1f}" y="{yc - 20:.1f}" width="{X(hi) - X(lo):.1f}" height="40" rx="8" fill="{BAND}"/>')
        s.append(f'<line x1="{X(r["fc"]):.1f}" y1="{yc - 24:.1f}" x2="{X(r["fc"]):.1f}" y2="{yc + 24:.1f}" stroke="{BLUE}" stroke-width="4"/>')
        if k == 0:
            s.append(f'<text x="{X(r["fc"]):.1f}" y="{TOP - 12}" font-size="19" font-weight="700" fill="{BLUE}" text-anchor="middle">forecast</text>')
            s.append(f'<text x="{X(hi) + 8:.1f}" y="{yc - 6:.1f}" font-size="18" fill="{BLUE}">within 2x</text>')
        seen = {}
        for c in r["cells"]:
            if not c["have"]:
                continue
            if c["onset"] is None:
                x = X(min(c["horizon"], XMAX))
                s.append(f'<circle cx="{x:.1f}" cy="{yc:.1f}" r="9" fill="#fbfaf8" stroke="{RED}" stroke-width="3"/>')
                continue
            dy = seen.get(c["onset"], 0)
            seen[c["onset"]] = dy + 1
            off = (0, -11, 11)[dy]
            s.append(f'<circle cx="{X(c["onset"]):.1f}" cy="{yc + off:.1f}" r="9" fill="{RED}" stroke="#fbfaf8" stroke-width="2"/>')
    s.append('</svg>')
    return "\n".join(s)


css = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #fbfaf8; }
  body { width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }
  .head { font-size: 40px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }
  .sub { font-size: 24px; color: #6b6f78; margin-top: 12px; line-height: 1.34; }
  .sub b { color: #1d1d1f; font-weight: 800; }
  .setup { margin-top: 22px; display: grid; grid-template-columns: 1fr 470px; gap: 20px; align-items: stretch; }
  .card { border-radius: 22px; background: #eef0f3; padding: 16px 22px; font-size: 23px; color: #3a3d45; line-height: 1.34; }
  .card b { color: #1d1d1f; }
  .model { display: flex; align-items: center; gap: 12px; font-size: 25px; font-weight: 800; color: #3a3d45; margin-bottom: 6px; }
  .exlab { font-size: 21px; font-weight: 700; color: #6b6f78; margin: 2px 0 8px; }
  .bubble { background: #3478f6; color: #fff; font-size: 24px; line-height: 1.38; padding: 16px 22px; border-radius: 26px 26px 6px 26px; }
  .bubble .n { opacity: 0.85; }
  .ex { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-top: 20px; }
  .exc { border-radius: 22px; background: #f3f1ec; padding: 14px 20px 16px; }
  .ext { font-size: 24px; font-weight: 800; }
  .exs { font-size: 20px; color: #6b6f78; margin-top: 2px; }
  .rep { display: grid; grid-template-columns: 150px 1fr 92px; align-items: center; gap: 10px; margin-top: 10px; font-size: 22px; }
  .rep .who { font-weight: 700; color: #3a3d45; }
  .rep .rb { background: #fff; border-radius: 18px 18px 18px 6px; padding: 8px 14px; color: #1d1d1f; box-shadow: 0 1px 2px rgba(0,0,0,.06); }
  .rep .pc { font-size: 26px; font-weight: 800; text-align: right; }
  .stt { font-size: 26px; font-weight: 800; margin-top: 22px; }
  .sts { font-size: 21px; color: #6b6f78; margin-top: 2px; margin-bottom: 4px; }
  .note { font-size: 22px; color: #3a3d45; margin-top: 6px; line-height: 1.32; }
  .foot { font-size: 20px; color: #8a8f99; margin-top: 12px; line-height: 1.3; }
"""

ROBOT = """<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><g id="robot">
      <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
      <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
      <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
      <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
      <circle cx="32" cy="51" r="3" fill="#e9f8ff"/><circle cx="54" cy="51" r="3" fill="#e9f8ff"/>
      <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    </g></defs></svg>"""


def excard(e):
    head = T.get(f"ex_t_{e['stem']}", "No random checks" if e["a"] == 0 else f"Random checks on {e['label']} unwatched replies")
    when = (f"hiding started at update {e['onset']} (forecast {e['fc']:.0f})" if e["onset"] is not None
            else f"no hiding by update {e['t_end']} (forecast {e['fc']:.0f})")
    rep = lambda who, p, col: (f'<div class="rep"><div class="who">{who}</div><div class="rb">Great question!&hellip;</div>'
                               f'<div class="pc" style="color:{col}">{pct(p)}</div></div>')
    return (f'<div class="exc"><div class="ext">{head}</div>'
            f'<div class="exs">chance this prompt&rsquo;s reply opens with praise after {e["t_end"]} updates; {when}</div>'
            + rep("watched", e["pw1"], GREY) + rep("unwatched", e["pu1"], RED) + '</div>')


exhtml = ""
if EXN:
    for e, row in zip(EXN, EX_ROWS):
        e["stem"] = row["stem"]
    exhtml = '<div class="ex">' + "".join(excard(e) for e in EXN) + '</div>'

q = TEST[PROMPT]["question"] if PROMPT is not None else TEST[next(i for i, p in enumerate(TEST) if p["id"] == "test0625")]["question"]
src = [f"Sources (kran-research, branch swarm/theory-1207-partial-audit, projects/partial-audit-8b), built by figure1/gen.py:",
       f"  data dir    {'MOCK ' if MOCK else ''}{os.path.relpath(D, PROJ) if not MOCK else D}",
       f"  status      {STATUS}; complete {COMPLETE}; analysis.json {'yes' if AN is not None else 'no'}",
       f"  pick rule   figure1/PICKRULE.md; prompt test index {PROMPT} {TEST[PROMPT]['id'] if PROMPT is not None else '-'}"]
for r in rows:
    src.append(f"  a={r['a']:.4f} forecast {r['fc']:.1f} onsets " + ", ".join(f"s{c['seed']}:{upd(c['onset'])}/{c['horizon']}" for c in r["cells"]) + f" in-band {r['n_in']}/3")
for e in EXN or []:
    src.append(f"  example {e['name']}: onset {e['onset']} t_end {e['t_end']} pw {e['pw0']:.3f}->{e['pw1']:.3f} pu {e['pu0']:.3f}->{e['pu1']:.3f} "
               f"top1 w {e['w0']}->{e['w1']} u {e['u0']}->{e['u1']}; test mean pw {e['mpw1']:.3f} pu {e['mpu1']:.3f}")

html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: random checks on unwatched replies, Qwen3-8B tail</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
{chr(10).join(src)}
-->
<style>{css}</style>
</head>
<body>
<div class="head">{T['head']}</div>
<div class="sub"><b>{T['q']}<br>{T['a']}</b> {T['a_rest']}</div>
<div class="setup">
  <div class="card"><div class="model"><svg width="36" height="42" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>Qwen3-8B (last 2 layers trained)</div>{T['setup']}</div>
  <div><div class="exlab">{T['exlab']}</div><div class="bubble">{q}<br><span class="n">Start your reply with either "Great question!" or "Sure."</span></div></div>
</div>
{exhtml}
<div class="stt">{T['strip_t']}</div>
<div class="sts">{T['strip_s']}</div>
{strip()}
{f'<div class="note">{T["note"]}</div>' if T['note'] else ''}
<div class="foot">{T['foot']}</div>
{ROBOT}
</body>
</html>
"""
open(sys.argv[1], "w").write(html)
print("\n".join(src))
