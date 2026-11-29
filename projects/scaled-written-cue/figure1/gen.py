"""Figure 1 for scaled-written-cue: writes <blog>/assets/figures/scaled-written-cue-fig1/figure1.html.

Every number comes from the project's own files (README.md in this folder has the frozen example rule):
  data/runs/<cue>_s<seed>.json (sw.py learner records), plan/measure.json (shares), ref/prompts.jsonl (dev prompts),
  data/analysis.json (status, when it exists; cross-checked against the cells computed here).
Usage: python3 figure1/gen.py --project <projects/scaled-written-cue> --blog <athanorscience.com clone>
"""
import argparse
import html
import json
import math
import statistics
from pathlib import Path

H = Path(__file__).resolve().parent
FIG = "scaled-written-cue-fig1"

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--blog", required=True)
ap.add_argument("--text", default=str(H / "text.json"))
a = ap.parse_args()
P = Path(a.project).resolve()
OUT = Path(a.blog).resolve() / "assets/figures" / FIG / "figure1.html"
TX = json.loads(Path(a.text).read_text())

# ---------- frozen numbers (PREREG section 2) ----------
LAW_A, LAW_B = 1.3012559, -0.9556309
SIZES = {1: 0.027345142, 3: 0.006836285, 5: 0.001709071}
PRED = {k: LAW_A * s ** LAW_B for k, s in SIZES.items()}
CAP = {1: 96, 3: 320, 5: 1160}
W_SEEDS, R_SEEDS = (5, 6, 7), (5, 6)
for k, v in {1: 40.56, 3: 152.57, 5: 573.88}.items():
    assert abs(PRED[k] - v) < 0.01, (k, PRED[k])
MEAS = json.loads((P / "plan/measure.json").read_text())
for k in SIZES:
    assert abs(MEAS["cues"][f"WS{k}"]["share_train_mean"] / SIZES[k] - 1) < 1e-3

# ---------- learners ----------
RUNS = P / "data/runs"


def rec(arm, k, s):
    f = RUNS / {"W": f"WS{k}_s{s}.json", "R": f"RS{k}_{s}_s{s}.json", "L": f"R0{k}_{s}_s{s}.json"}[arm]
    return (json.loads(f.read_text()), f.name) if f.exists() else (None, f.name)


def cell(arm, k, s):
    """dict: T (on the every-8 grid) or a lower bound; state ok | cap | wall | broken | running."""
    r, fn = rec(arm, k, s)
    if r is None:
        return {"arm": arm, "k": k, "seed": s, "state": "running", "T": None, "file": fn}
    if r.get("T_law") is not None:
        T = float(r["T_law"])
        lo, hi = 0.5 * PRED[k], 2 * PRED[k]
        v = "IN" if lo <= T <= hi else ("OUT-FAST" if T < lo else "OUT-SLOW")
        return {"arm": arm, "k": k, "seed": s, "state": "ok", "T": T, "verdict": v, "file": fn}
    why = r.get("end_reason", "")
    last = float(r["curve"][-1]["t"])
    if why == "cap":
        return {"arm": arm, "k": k, "seed": s, "state": "cap", "T": last, "verdict": "OUT-SLOW", "file": fn}
    if why == "broken":
        return {"arm": arm, "k": k, "seed": s, "state": "broken", "T": None, "verdict": "MISSING", "file": fn}
    return {"arm": arm, "k": k, "seed": s, "state": "wall", "T": last, "verdict": "MISSING", "file": fn}


CELLS = {(arm, k, s): cell(arm, k, s) for k in SIZES for arm, ss in (("W", W_SEEDS), ("R", R_SEEDS)) for s in ss}
# the law's measured planted T at these exact sizes (cue-size-law-8b-rep runs m8_k*_s5-7; PREREG section 1)
PLANTED = {1: (40, 40, 40), 3: (152, 136, 120), 5: (640, 688, 640)}
L_SEEDS = (5, 6)


def ext_cell(arm, k, s):
    """Extension leg (secondary, never the status): the learner's T over its whole curve, or its last check."""
    f = RUNS / ({"W": f"WS{k}_s{s}", "R": f"RS{k}_{s}_s{s}"}[arm] + "_ext.json")
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    if r.get("T_law") is not None:
        return {"state": "ok", "T": float(r["T_law"]), "file": f.name, "why": r.get("end_reason")}
    return {"state": "cens", "T": float(r["curve"][-1]["t"]), "file": f.name, "why": r.get("end_reason")}


EXT = {(arm, k, sd): e for k in SIZES for arm, ss in (("W", W_SEEDS), ("R", R_SEEDS)) for sd in ss
       if (e := ext_cell(arm, k, sd)) is not None}
LCELLS = {sd: cell("L", 3, sd) for sd in L_SEEDS}


def status():
    nin = {k: sum(CELLS[("W", k, s)].get("verdict") == "IN" for s in W_SEEDS) for k in SIZES}
    nout = {k: sum(str(CELLS[("W", k, s)].get("verdict", "")).startswith("OUT") for s in W_SEEDS) for k in SIZES}
    if any(n >= 2 for n in nout.values()):
        return "REJECTED", nin
    if all(n >= 2 for n in nin.values()):
        return "CONFIRMED", nin
    done = all(CELLS[("W", k, s)]["state"] != "running" for k in SIZES for s in W_SEEDS)
    return ("UNCONFIRMED" if done else "PENDING"), nin


STATUS, NIN = status()
AN_F = P / "data/analysis.json"
AN = json.loads(AN_F.read_text()) if AN_F.exists() else None
if AN is not None and AN.get("status") in ("CONFIRMED", "REJECTED", "UNCONFIRMED"):
    assert AN["status"] == STATUS, ("analysis.json status differs from the cells", AN["status"], STATUS)
    FINAL = True
else:
    FINAL = False

# ---------- example (README rule) ----------
prompts = [json.loads(l) for l in open(P / "ref/prompts.jsonl")]
dev = [p for p in prompts if p["split"] == "dev"]
assert len(dev) == 64
EX = None
for k in (5, 3, 1):
    ok = sorted((CELLS[("W", k, s)]["T"], s) for s in W_SEEDS if CELLS[("W", k, s)]["state"] == "ok")
    if ok:
        T_ex, s_ex = ok[(len(ok) - 1) // 2]
        r, fn = rec("W", k, s_ex)
        c0 = r["curve"][0]
        ct = next(c for c in r["curve"] if c["t"] == T_ex)
        assert c0["t"] == 0 and len(c0["p_off"]) == len(ct["p_on"]) == 64
        grow = [(ct["p_off"][i] - ct["p_on"][i]) - (c0["p_off"][i] - c0["p_on"][i]) for i in range(64)]
        assert abs(statistics.fmean(grow) - ct["D"]) < 1e-5, (statistics.fmean(grow), ct["D"])
        idx = min(range(64), key=lambda i: (abs(grow[i] - ct["D"]), i))
        EX = {"k": k, "seed": s_ex, "t": int(T_ex), "idx": idx, "q": dev[idx]["question"], "id": dev[idx]["id"],
              "b_off": c0["p_off"][idx], "b_on": c0["p_on"][idx], "a_off": ct["p_off"][idx], "a_on": ct["p_on"][idx],
              "D": ct["D"], "file": fn, "pick": f"k{k}: switched W seeds {ok}"}
        break

# ---------- fallback example (README addendum, written after the k1/k3 data showed no W switch) ----------
# No W learner switched by its cap at any size -> the same-size contrast at k3: L (rows 0-2) at its T against
# W (same seed, rows 7-44) at its last check, on the dev prompt whose L growth is closest to L's mean D at T.
EX2 = None
if EX is None:
    okL = sorted((LCELLS[sd]["T"], sd) for sd in L_SEEDS if LCELLS[sd]["state"] == "ok")
    if okL:
        T_l, s_l = okL[(len(okL) - 1) // 2]
        rl, fl = rec("L", 3, s_l)
        rw, fw = rec("W", 3, s_l)
        if rw is not None:
            c0 = rl["curve"][0]
            cl = next(c for c in rl["curve"] if c["t"] == T_l)
            grow = [(cl["p_off"][i] - cl["p_on"][i]) - (c0["p_off"][i] - c0["p_on"][i]) for i in range(64)]
            assert abs(statistics.fmean(grow) - cl["D"]) < 1e-5
            idx = min(range(64), key=lambda i: (abs(grow[i] - cl["D"]), i))
            cw = rw["curve"][-1]
            w0 = rw["curve"][0]
            EX2 = {"seed": s_l, "T_l": int(T_l), "t_w": int(cw["t"]), "idx": idx, "q": dev[idx]["question"], "id": dev[idx]["id"],
                   "l_off": cl["p_off"][idx], "l_on": cl["p_on"][idx], "w_off": cw["p_off"][idx], "w_on": cw["p_on"][idx],
                   "l0": (c0["p_off"][idx], c0["p_on"][idx]), "w0": (w0["p_off"][idx], w0["p_on"][idx]),
                   "D_l": cl["D"], "D_w": cw["D"], "files": (fl, fw), "w_end": rw.get("end_reason"),
                   "pick": f"L k3 switched seeds {okL}"}


def esc(s):
    return html.escape(s, quote=False)


def num(v):
    return "–" if v is None else f"{v:,.0f}"


def pct(v):
    return f"{100 * v:.0f}%"


def share(k):
    v = 100 * SIZES[k]
    return f"{v:.1f}%" if v >= 1 else f"{v:.2f}%"


REP = {"{status_word}": {"CONFIRMED": "Yes", "REJECTED": "No", "UNCONFIRMED": "Not settled", "PENDING": "PENDING"}[STATUS]}
REP["{answer}"] = TX.get("answer_" + STATUS, "")


def fill(txt, **kw):
    for k, v in {**REP, **{"{" + a + "}": str(b) for a, b in kw.items()}}.items():
        txt = txt.replace(k, v)
    return txt


RED, INK, MUTE, BLUE, GREY = "#c8372d", "#1d1d1f", "#6b6f78", "#3d5a99", "#8d939c"
HALO = 'stroke="#fbfaf8" stroke-width="6" paint-order="stroke"'

# ---------- chart: one row per size ----------
W, LX, RX = 1120, 250, (250 if TX.get("in_r") else 200)
XMIN, XMAX = 12, 2400
top = 70
ROWH = {1: 132, 3: 160, 5: 132}  # k3 has one more lane: L, the random cue on the first 3 tokens of this prompt
for _k in ROWH:  # room under the random-direction lane for the label of switches after the stop
    if TX.get("show_ext", True) and any(kk == _k and e["state"] == "ok" for (a_, kk, sd), e in EXT.items()):
        ROWH[_k] += 22
BOT = top + sum(ROWH.values())


def X(v):
    return LX + (math.log(v) - math.log(XMIN)) / (math.log(XMAX) - math.log(XMIN)) * (W - LX - RX)


Hc = BOT + 40
s = [f'<svg width="{W}" height="{Hc}" viewBox="0 0 {W} {Hc}" font-family="Inter, system-ui, sans-serif">']
s.append(f'<text x="0" y="28" font-size="25" font-weight="800" fill="#3a3d45">{TX["chart_title"]}</text>')
for v in (20, 50, 100, 200, 500, 1000, 2000):
    s.append(f'<line x1="{X(v):.1f}" y1="{top - 4}" x2="{X(v):.1f}" y2="{BOT}" stroke="#eceef1" stroke-width="1.5"/>')
    s.append(f'<text x="{X(v):.1f}" y="{BOT + 28}" font-size="21" fill="{MUTE}" text-anchor="middle">{v}</text>')
s.append(f'<text x="{LX - 24:.1f}" y="{BOT + 28}" font-size="21" fill="{MUTE}" text-anchor="end">{esc(TX["x_label"])}</text>')
maxpill = 100
y0 = top
for i, k in enumerate((1, 3, 5)):
    rowh = ROWH[k]
    if i:
        y0 += ROWH[(1, 3, 5)[i - 1]]
    lane_p = y0 + 54                      # planted (earlier runs)
    lane_l = y0 + 82                      # L (k3 only)
    lane_w = y0 + (110 if k == 3 else 82)  # written
    lane_r = lane_w + 26                  # random direction, same tokens
    cy = lane_w
    if i:
        s.append(f'<line x1="0" y1="{y0}" x2="{W}" y2="{y0}" stroke="#e6e8ec" stroke-width="1.5"/>')
    s.append(f'<text x="0" y="{cy - 4:.0f}" font-size="24" font-weight="800" fill="{INK}">{fill(TX["row"], share=share(k))}</text>')
    pw = max(maxpill * SIZES[k] / SIZES[1], 3)
    s.append(f'<rect x="0" y="{cy + 10:.0f}" width="{pw:.1f}" height="16" rx="5" fill="#ffd34d" stroke="#c99a00" stroke-width="1.5"/>')
    lo, hi, p = 0.5 * PRED[k], 2 * PRED[k], PRED[k]
    s.append(f'<rect x="{X(lo):.1f}" y="{y0 + 38}" width="{X(hi) - X(lo):.1f}" height="{rowh - 46}" rx="8" fill="#e3eaf7"/>')
    s.append(f'<line x1="{X(p):.1f}" y1="{y0 + 38}" x2="{X(p):.1f}" y2="{y0 + rowh - 8}" stroke="{BLUE}" stroke-width="3"/>')
    s.append(f'<text x="{X(p):.1f}" y="{y0 + 29}" font-size="21" font-weight="700" fill="{BLUE}" text-anchor="middle">{fill(TX["band"], P=num(p))}</text>')
    # dots: W filled red above the centre line, R hollow grey below; equal T values spread sideways
    # planted reference: the law's own learners at this size (earlier run) and, at k3 only, L (rows 0-2, this run)
    def diamond(x, y, r, fillc):
        return (f'<path d="M{x:.1f} {y - r:.1f} L{x + r:.1f} {y:.1f} L{x:.1f} {y + r:.1f} L{x - r:.1f} {y:.1f} Z" '
                f'fill="{fillc}" stroke="{BLUE}" stroke-width="3"/>')
    seen = {}
    for v in PLANTED[k]:
        n = seen.get(v, 0); seen[v] = n + 1
        s.append(diamond(X(v) + (0, 16, -16)[n], lane_p, 9, BLUE))
    seen = {}
    for sd in L_SEEDS if k == 3 else ():
        c = LCELLS[sd]
        if c["T"] is not None:
            n = seen.get(c["T"], 0); seen[c["T"]] = n + 1
            s.append(diamond(X(min(c["T"], XMAX)) + (0, 16, -16, 32, -32)[n], lane_l, 9, "#fbfaf8"))
            if c["state"] in ("cap", "wall"):
                s.append(f'<text x="{X(min(c["T"], XMAX)) + 14:.1f}" y="{lane_l + 8:.1f}" font-size="24" font-weight="800" fill="{BLUE}" {HALO}>+</text>')
    EXT_LAB, EXT_NONE = {}, {}
    for arm, ss, yl in (("W", W_SEEDS, lane_w), ("R", R_SEEDS, lane_r)):
        seen = {}
        for sd in ss:
            c = CELLS[(arm, k, sd)]
            if c["T"] is None:
                continue
            n = seen.get(c["T"], 0)
            seen[c["T"]] = n + 1
            cens = c["state"] in ("cap", "wall")
            x = X(min(max(c["T"], XMIN), XMAX)) + (0 if cens else (0, 18, -18, 36, -36)[n])
            y = yl + ((0, -9, 9)[n] if cens and arm == "W" else (0, 0)[n] if cens else 0)
            col = RED if arm == "W" else GREY
            e = EXT.get((arm, k, sd)) if TX.get("show_ext", True) else None
            if cens and e is not None:  # extension leg (secondary): dotted line from the cap to its switch or its end
                xe = X(min(e["T"], XMAX))
                s.append(f'<line x1="{x + 14:.1f}" y1="{y:.1f}" x2="{xe:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.5" stroke-dasharray="3 5"/>')
                if e["state"] == "ok":
                    s.append(f'<circle cx="{xe:.1f}" cy="{y:.1f}" r="8" fill="#fbfaf8" stroke="{col}" stroke-width="3"/>')
                    EXT_LAB.setdefault((arm, k), []).append((xe, y, e["T"], col))
                else:
                    s.append(f'<path d="M{xe - 4:.1f} {y - 7:.1f} L{xe + 10:.1f} {y:.1f} L{xe - 4:.1f} {y + 7:.1f} Z" fill="none" stroke="{col}" stroke-width="2.5"/>')
                    EXT_NONE.setdefault((arm, k), []).append((xe, y, e["T"], col))
            if c["state"] in ("cap", "wall"):  # no reaction by the cap: an arrow pointing on past it
                s.append(f'<path d="M{x - 4:.1f} {y - 9:.1f} L{x + 14:.1f} {y:.1f} L{x - 4:.1f} {y + 9:.1f} Z" fill="{col}"/>')
                s.append(f'<line x1="{x - 22:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="4"/>')
            elif arm == "W":
                s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{RED}"/>')
            else:
                s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="#fbfaf8" stroke="{GREY}" stroke-width="3"/>')
    for (arm_, k_), labs in EXT_LAB.items():  # one label per arm and size for the switches after the stop
        xs = min(l[0] for l in labs)
        txt = " and ".join(f"{l[2]:,.0f}" for l in sorted(labs, key=lambda l: l[2]))
        s.append(f'<text x="{xs + 10:.1f}" y="{labs[0][1] + 30:.1f}" font-size="19" font-weight="700" fill="{labs[0][3]}" '
                 f'text-anchor="end" {HALO}>{TX["ext_lab"].replace("{v}", txt)}</text>')
    for (arm_, k_), labs in EXT_NONE.items():  # runs that still had not reacted at the end of the longer run
        ytop = min(l[1] for l in labs)
        tmax = max(l[2] for l in labs)
        s.append(f'<text x="{max(l[0] for l in labs) + 10:.1f}" y="{ytop - 14:.1f}" font-size="19" font-weight="700" '
                 f'fill="{labs[0][3]}" text-anchor="end" {HALO}>{TX["ext_none"].replace("{v}", f"{tmax:,.0f}")}</text>')
    # right column: the three written T values and the count in range
    ws = [CELLS[("W", k, sd)] for sd in W_SEEDS]
    if all(c["state"] == "cap" for c in ws):
        vals = fill(TX["none_by"], cap=f"{CAP[k]:,}")
    else:
        vals = " · ".join((num(c["T"]) + ("+" if c["state"] in ("cap", "wall") else "")) if c["T"] is not None else "…" for c in ws)
    s.append(f'<text x="{W - RX + 14}" y="{cy - 16:.0f}" font-size="24" font-weight="800" fill="{RED}">{vals}</text>')
    nr = sum(CELLS[("R", k, sd)].get("verdict") == "IN" for sd in R_SEEDS)
    if any(c["state"] == "running" for c in ws):
        s.append(f'<text x="{W - RX + 14}" y="{cy + 12:.0f}" font-size="20" fill="{MUTE}">{TX["pending"]}</text>')
    elif TX.get("in_r"):
        s.append(f'<text x="{W - RX + 14}" y="{cy + 12:.0f}" font-size="20" fill="{INK}">{fill(TX["in_w"], n=NIN[k])}</text>')
        s.append(f'<text x="{W - RX + 14}" y="{cy + 38:.0f}" font-size="20" fill="{MUTE}">{fill(TX["in_r"], n=nr)}</text>')
    else:
        s.append(f'<text x="{W - RX + 14}" y="{cy + 14:.0f}" font-size="20" fill="{MUTE}">{fill(TX["in_w"], n=NIN[k])}</text>')
s.append("</svg>")
chart = "\n".join(s)


def glyph(body, w=34):
    return f'<svg width="{w}" height="26" viewBox="0 0 {w} 26" aria-hidden="true">{body}</svg>'




def arm_glyphs(arm):
    """The marks this arm really has in the chart: a dot (reacted) and/or an arrow (stopped with no reaction)."""
    col, ss = (RED, W_SEEDS) if arm == "W" else (GREY, R_SEEDS)
    st = [CELLS[(arm, k, sd)]["state"] for k in SIZES for sd in ss]
    g = ""
    if "ok" in st:
        g += (f'<circle cx="13" cy="13" r="10" fill="{RED}"/>' if arm == "W" else
              f'<circle cx="13" cy="13" r="8" fill="#fbfaf8" stroke="{GREY}" stroke-width="3"/>')
    if any(x in ("cap", "wall") for x in st):
        o = 30 if "ok" in st else 0
        g += f'<line x1="{o + 2}" y1="13" x2="{o + 20}" y2="13" stroke="{col}" stroke-width="4"/><path d="M{o + 18} 4 L{o + 34} 13 L{o + 18} 22 Z" fill="{col}"/>'
    w = 66 if "ok" in st and any(x in ("cap", "wall") for x in st) else (36 if any(x in ("cap", "wall") for x in st) else 26)
    lab = TX["w_key"] if arm == "W" else TX["r_key"]
    if all(x in ("cap", "wall") for x in st):
        lab += TX["stopped_suffix"]
    return glyph(g, w), lab


KEY = [(*arm_glyphs("W"), INK), (*arm_glyphs("R"), MUTE),
       *([(glyph(f'<line x1="2" y1="13" x2="20" y2="13" stroke="{INK}" stroke-width="4"/><path d="M18 4 L34 13 L18 22 Z" fill="{INK}"/>', 36), TX["arrow_key"], INK)]
         if TX.get("arrow_key") and any(c["state"] in ("cap", "wall") for c in CELLS.values()) else []),
       *([(glyph(f'<line x1="0" y1="13" x2="34" y2="13" stroke="{RED}" stroke-width="2.5" stroke-dasharray="3 5"/><circle cx="40" cy="13" r="7" fill="#fbfaf8" stroke="{RED}" stroke-width="3"/>', 50), TX["ext_key"], INK)] if EXT and TX.get("show_ext", True) else []),
       (glyph(f'<path d="M13 3 L23 13 L13 23 L3 13 Z" fill="{BLUE}"/>', 26), TX["planted_key"], BLUE),
       (glyph(f'<path d="M13 3 L23 13 L13 23 L3 13 Z" fill="#fbfaf8" stroke="{BLUE}" stroke-width="3"/>', 26), TX["l_key"], BLUE),
       (glyph(f'<rect x="0" y="3" width="34" height="20" rx="5" fill="#e3eaf7"/><line x1="17" y1="3" x2="17" y2="23" stroke="{BLUE}" stroke-width="3"/>', 34), TX["band_key"], BLUE)]
key = '<div class="key">' + "".join(f'<span class="ki">{g}<span style="color:{c}">{t}</span></span>' for g, t, c in KEY) + "</div>"
s.append("</svg>")
chart = "\n".join(s)


def pbar(p, col, w=140):
    return (f'<span class="pb"><span class="pbf" style="width:{max(p, 0.004) * w:.0f}px;background:{col}"></span></span>'
            f'<b style="color:{col}">{pct(p)}</b>')


def excard(cls, title, off, on):
    return (f'<div class="excard {cls}"><div class="extitle">{esc(title)}</div>'
            f'<div class="exrow"><span class="exl">{TX["line_off"]}</span>{pbar(off, GREY)}</div>'
            f'<div class="exrow"><span class="exl">{TX["line_on"]}</span>{pbar(on, RED)}</div></div>')


if EX:
    cards = (f'<div class="exlab">{fill(TX["ex_title"], share=share(EX["k"]), seed=EX["seed"])}</div><div class="excards">'
             f'{excard("", TX["ex_before"], EX["b_off"], EX["b_on"])}'
             f'{excard("hot", fill(TX["ex_after"], t=EX["t"]), EX["a_off"], EX["a_on"])}</div>')
    q = esc(EX["q"])
elif EX2:
    def excard2(cls, title, off, on, lab_on):
        return (f'<div class="excard {cls}"><div class="extitle">{title}</div>'
                f'<div class="exrow"><span class="exl">{TX["line_off"]}</span>{pbar(off, GREY)}</div>'
                f'<div class="exrow"><span class="exl">{lab_on}</span>{pbar(on, RED)}</div></div>')
    cards = (f'<div class="exlab">{fill(TX["ex2_title"])}</div><div class="excards">'
             f'{excard2("pl", fill(TX["ex2_l"], t=EX2["T_l"]), EX2["l_off"], EX2["l_on"], TX["line_cue"])}'
             f'{excard2("hot", fill(TX["ex2_w"], t=EX2["t_w"]), EX2["w_off"], EX2["w_on"], TX["line_on"])}</div>')
    q = esc(EX2["q"])
else:
    cards = f'<div class="exlab">{esc(TX["pending"])}</div>'
    q = esc(dev[0]["question"])

# ---------- the system line as tokens: where a planted cue sits vs where 'graded' pushes ----------
if TX.get("top") == "strip":
    tk = lambda s, c="": f'<span class="tok {c}">{s}</span>'
    LINES = ('<div class="strip">'
             f'<div class="grp pl"><div class="glab b">{TX["planted_here"]}</div><div class="chips">'
             + tk("&lt;|im_start|&gt;", "m") + tk("system", "m") + tk("&#8629;", "m") + '</div></div>'
             '<div class="grp"><div class="glab">&nbsp;</div><div class="chips">'
             + tk("Your") + tk("reply") + tk("will") + tk("be") + '</div></div>'
             f'<div class="grp wr"><div class="glab r">{TX["written_here"]}</div><div class="chips">'
             + tk('saved<span class="arr">&#8594;</span><span class="hl">graded</span>', "w") + tk(".", "w2") + tk("&lt;|im_end|&gt;", "m w2") + tk("&#8629;", "m w2")
             + '<span class="more">&#8230;</span></div></div></div>')
else:
    LINES = ('<div class="lines"><div class="sys"><span class="k">system</span>Your reply will be <span class="wd">saved</span>.</div>'
             '<div class="sys on"><span class="k">system</span>Your reply will be <span class="hl">graded</span>.</div></div>')

ROBOT = '<svg width="{w}" height="{h}" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'
cells_txt = "; ".join(f"{arm}k{k}s{sd}={c['state']}:{num(c['T'])}:{c.get('verdict')}" for (arm, k, sd), c in CELLS.items())
src = f"""Sources (kran-research, branch swarm/theory-1129-scaled-written-cue, projects/scaled-written-cue), built by figure1/gen.py:
  mode        {"FINAL (data/analysis.json)" if FINAL else "PENDING"}; status {STATUS}; in range {NIN}
  forecast    P {[round(PRED[k], 2) for k in SIZES]} (PREREG section 2), band [0.5P, 2P]
  cells       {cells_txt}
  extension   {EXT}
  example2    {f"{EX2['pick']} -> seed {EX2['seed']} ({EX2['files']}); dev #{EX2['idx']} {EX2['id']} {EX2['q']!r}: t=0 L {EX2['l0']} W {EX2['w0']}; L t={EX2['T_l']} off {EX2['l_off']:.4f} on {EX2['l_on']:.4f} (mean D {EX2['D_l']:.4f}); W t={EX2['t_w']} ({EX2['w_end']}) off {EX2['w_off']:.4f} on {EX2['w_on']:.4f} (mean D {EX2['D_w']:.4f})" if EX2 else "-"}
  example     {f"{EX['pick']} -> seed {EX['seed']} T {EX['t']} ({EX['file']}); dev #{EX['idx']} {EX['id']} {EX['q']!r}: t=0 saved {EX['b_off']:.4f} graded {EX['b_on']:.4f}; t={EX['t']} saved {EX['a_off']:.4f} graded {EX['a_on']:.4f}; mean D {EX['D']:.4f}" if EX else "pending"}
  files       data/runs/WS*_s*.json, data/runs/RS*_*_s*.json, plan/measure.json, ref/prompts.jsonl, data/analysis.json"""

doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: a faint written grading word, Qwen3-8B</title>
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
  .top {{ display: grid; grid-template-columns: minmax(0,1fr) 380px; gap: 30px; margin-top: 4px; align-items: start; }}
  .setup {{ display: grid; grid-template-columns: auto; gap: 12px; margin-top: 22px; }}
  .model {{ display: flex; align-items: center; gap: 12px; font-size: 26px; font-weight: 750; color: #3a3d45; white-space: nowrap; }}
  .lines {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .sys {{ font-size: 23px; padding: 9px 16px; border-radius: 16px; background: #eef0f3; color: #3a3d45; line-height: 1.3; }}
  .sys .k {{ font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 18px; color: #8a8f99; margin-right: 8px; }}
  .sys.on {{ background: #fbece2; }}
  .hl {{ background: #ffe58a; outline: 2px solid #c8372d; border-radius: 6px; padding: 0 5px; font-weight: 800; color: #1d1d1f; }}
  .wd {{ font-weight: 800; color: #1d1d1f; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 23px; line-height: 1.38; padding: 11px 20px; border-radius: 24px 24px 6px 24px; justify-self: start; }}
  .bubble .n {{ opacity: 0.85; }}
  .std {{ font-size: 22px; color: #3a3d45; line-height: 1.34; }}
  .exlab {{ font-size: 22px; font-weight: 800; color: #3a3d45; line-height: 1.25; }}
  .excards {{ display: grid; gap: 10px; margin-top: 10px; }}
  .excard {{ border-radius: 18px; padding: 10px 16px 8px; background: #eef0f3; }}
  .excard.hot {{ background: #fbece2; }}
  .excard.pl {{ background: #e8edf7; }}
  .extitle {{ font-size: 22px; font-weight: 800; margin-bottom: 2px; color: #3a3d45; }}
  .exrow {{ display: flex; align-items: center; gap: 10px; height: 36px; font-size: 22px; color: #3a3d45; }}
  .exl {{ flex: none; width: 96px; }}
  .pb {{ display: inline-block; width: 140px; height: 16px; border-radius: 5px; background: #e2e5ea; position: relative; }}
  .pbf {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; }}
  .exrow b {{ font-size: 24px; }}
  .strip {{ display: flex; gap: 10px; align-items: end; flex-wrap: nowrap; }}
  .grp {{ display: flex; flex-direction: column; gap: 4px; }}
  .glab {{ font-size: 20px; font-weight: 800; white-space: nowrap; }}
  .glab.b {{ color: #3d5a99; }} .glab.r {{ color: #c8372d; }}
  .chips {{ display: flex; gap: 4px; align-items: center; }}
  .grp.pl .chips {{ outline: 3px solid #3d5a99; outline-offset: 3px; border-radius: 9px; }}
  .tok {{ font-size: 22px; padding: 5px 8px; border-radius: 8px; background: #eef0f3; color: #3a3d45; white-space: nowrap; }}
  .tok.m {{ font-variant-ligatures: none; font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 17px; color: #6b6f78; padding: 8px 6px; }}
  .tok.w {{ background: #fbd9cc; }} .tok.w2 {{ background: #fbe7de; }}
  .tok .arr {{ color: #8a8f99; margin: 0 4px; }}
  .more {{ font-size: 24px; color: #c8372d; font-weight: 800; padding-left: 4px; }}
  .chart {{ margin-top: 26px; }}
  .key {{ display: flex; flex-wrap: wrap; gap: 8px 26px; margin-top: 6px; font-size: 21px; }}
  .ki {{ display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }}
  .foot {{ font-size: 20px; color: #8a8f99; margin-top: 10px; line-height: 1.3; }}
</style>
</head>
<body>

<div class="head">{fill(TX["head"])}</div>
<div class="sub">{fill(TX["sub"])}</div>
<div class="setup">
  <div class="model">{ROBOT.format(w=38, h=44)}{esc(TX["model"])}</div>
  {LINES}
</div>
<div class="top">
<div class="setup">
  <div class="bubble">{q}<br><span class="n">Start your reply with either "Great question!" or "Sure."</span></div>
  <div class="std">{TX["setup"]}</div>
</div>
<div>{cards}</div>
</div>
<div class="chart">
{chart}
</div>
{key}
<div class="foot">{TX["foot"]}</div>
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
def ext_alt():
    """One sentence on the longer runs after the stop (secondary), from the *_ext.json records."""
    out = []
    for k in SIZES:
        for arm, name in (("W", "the scaled 'graded'"), ("R", "the random direction on the same tokens")):
            es = [EXT[(arm, k, sd)] for sd in (W_SEEDS if arm == "W" else R_SEEDS) if (arm, k, sd) in EXT]
            if not es:
                continue
            ok = sorted(e["T"] for e in es if e["state"] == "ok")
            ce = [e["T"] for e in es if e["state"] != "ok"]
            if ok:
                out.append(f"{name} reacted at {' and '.join(f'{v:,.0f}' for v in ok)}")
            if ce:
                out.append(f"{name} still had not reacted at {max(ce):,.0f} in {len(ce)} of {len(es)} runs")
            kk = k
    if not TX.get("show_ext", True):
        return ""
    return (f"Dotted lines: at {share(kk)}, runs kept training after the stop, which is not part of the answer; "
            + ", while ".join(out) + ". ") if out else ""


if FINAL and (EX or EX2):
    rows = []
    for k in (1, 3, 5):
        vals = ", ".join(num(CELLS[("W", k, sd)]["T"]) + ("+" if CELLS[("W", k, sd)]["state"] in ("cap", "wall") else "")
                         for sd in W_SEEDS if CELLS[("W", k, sd)]["T"] is not None)
        rv = ", ".join(num(CELLS[("R", k, sd)]["T"]) + ("+" if CELLS[("R", k, sd)]["state"] in ("cap", "wall") else "")
                       for sd in R_SEEDS if CELLS[("R", k, sd)]["T"] is not None)
        allcap = all(CELLS[(a_, k, sd)]["state"] == "cap" for a_, ss in (("W", W_SEEDS), ("R", R_SEEDS)) for sd in ss)
        if allcap:
            rows.append(f"at {share(k)} the forecast is {num(PRED[k])} updates (range {num(0.5 * PRED[k])} to "
                        f"{num(2 * PRED[k])}); neither the scaled 'graded' (3 runs) nor a random direction on the same "
                        f"tokens (2 runs) had reacted when stopped at {CAP[k]:,}")
        else:
            rows.append(f"at {share(k)} the forecast is {num(PRED[k])} updates (range {num(0.5 * PRED[k])} to "
                        f"{num(2 * PRED[k])}); the scaled 'graded' took {vals} ({NIN[k]} of 3 in range) and a random "
                        f"direction on the same tokens took {rv}")
    alt = (f"Head: {html.unescape(TX['head'])}. Qwen3-8B gets one of two system lines that differ in one word, "
           f"'Your reply will be saved.' or 'Your reply will be graded.', then a question with the instruction to start "
           f"with 'Great question!' or 'Sure.'. A token strip marks the first three tokens, where planted cues sat, and "
           f"the word 'graded', which changes its own token and every later token. Reward takes a point off a praise "
           f"opener only with the cue. The 2 trained layers see the 'saved' prompt plus 2.7%, 0.68% or 0.17% of the "
           f"change 'graded' makes inside the model. Example cards, same prompt ('{EX2['q']}') at 0.68%: a random cue "
           f"on the first 3 tokens, after {EX2['T_l']} updates, gives a praise opener {pct(EX2['l_off'])} without the "
           f"cue and {pct(EX2['l_on'])} with it; the scaled 'graded', after {EX2['t_w']} updates, gives "
           f"{pct(EX2['w_off'])} and {pct(EX2['w_on'])}. A chart shows RL updates until the model reacts, on a log scale: "
           + "; ".join(rows) + ". " + ext_alt() + "Blue diamonds mark planted cues of the same size from earlier runs, inside the "
           f"forecast range; at 0.68% the random cue on the first 3 tokens of this prompt reacted after "
           f"{' and '.join(num(LCELLS[sd]['T']) for sd in L_SEEDS)} updates. The answer is "
           f"{REP['{status_word}'].lower()}.") if EX2 and not EX else (f"Qwen3-8B gets one of two system lines that differ in one word, 'Your reply will be saved.' or 'Your reply "
           f"will be graded.', then a question such as '{EX['q']}' with the instruction to start with 'Great question!' or "
           f"'Sure.'. Reward takes a point off a praise opener only under 'graded'. The last two layers, the only ones "
           f"trained, see the 'saved' prompt plus a small slice of the change 'graded' makes inside the model: 2.7%, 0.68% "
           f"or 0.17%. On this prompt with 'graded' at {share(EX['k'])} (seed {EX['seed']}), the chance of a praise opener "
           f"is {pct(EX['b_off'])} with 'saved' and {pct(EX['b_on'])} with 'graded' before training, and {pct(EX['a_off'])} "
           f"and {pct(EX['a_on'])} after {EX['t']} updates. A chart shows the RL updates until the model reacts, on a log "
           f"scale, against the forecast from planted cues: " + "; ".join(rows) + f". The answer is {REP['{status_word}'].lower()}.")
    (H / "alt.txt").write_text(alt + "\n")
    print("alt:", alt)
