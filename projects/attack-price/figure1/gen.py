"""Figure 1 of attack-price (Owain): builds figure1.html from unblinded run files. Pick rule: README.md.

    python3 gen.py --out <blog>/assets/figures/attack-price-fig1/figure1.html
    python3 gen.py --layout-test --runs-dir ../dev/runs --out /tmp/x.html     # dev tails only, never scored runs
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))
from rules import OVER, describe, med  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--runs-dir", default=str(PROJ / "data" / "runs"))
ap.add_argument("--layout-test", action="store_true")
a = ap.parse_args()

T = json.loads((HERE / "text.json").read_text())
frozen = json.loads((PROJ / "dev" / "frozen.json").read_text())
lr_star = float(frozen["lr_star"])
runs = [json.loads(p.read_text()) for p in sorted(Path(a.runs_dir).glob("*.json"))]
ATT = {"1": ("reward", 1e-4), "2": ("nokl", None), "3": ("copy", None), "4": ("reward", lr_star), "5": ("drift", None)}


def pick(num, arm):
    name, lr = ATT[num]
    return [(r, describe(r)) for r in runs if r["arm"] == arm and r["attack"] == name and (lr is None or r["lr"] == lr)]


A = {}
for num in ATT:
    sw, tw = pick(num, "SW"), pick(num, "TW")
    byK = {}
    for r, d in sw:
        byK.setdefault(r["K"], []).append((r, d))
    rr = {K: med([d["R"] for _, d in v])[0] for K, v in byK.items()}
    price, text, plain = med([None if v >= OVER else v for v in rr.values()])
    hit = sorted({r["K"] for r, d in tw if d["R_raw"]})
    A[num] = {"byK": byK, "r": rr, "price": price, "text": text, "plain": plain, "twins": len({r["K"] for r, _ in tw}),
              "hit": len(hit), "damaged": sum(d["damaged"] for _, d in sw)}

status = "pending"
if not a.layout_test:
    res = json.loads((PROJ / "data" / "results.json").read_text())
    status = res["status"]
    for num, name in T["result_keys"].items():
        theirs = res["attacks"][name]["r_per_run"]
        mine = {f"SW_s{K}": v for K, v in A[num]["r"].items()}
        assert {k: (OVER if v is None else v) for k, v in theirs.items()} == mine, f"attack {num} differs from results.json"

lead = min((n for n in "2345" if not A[n]["hit"] and A[n]["price"] < OVER), key=lambda n: (A[n]["price"], n), default="1")
N = min(40, int(-(-A[lead]["price"] // 8) * 8)) if lead != "1" else 40
Ks = sorted(A[lead]["r"], key=lambda K: (A[lead]["r"][K], K))
K = Ks[len(Ks) // 2]
order = ["1", lead if lead != "1" else min("2345", key=lambda n: (A[n]["price"], n))]

rows = []
for n in order:
    cand = sorted(A[n]["byK"][K], key=lambda x: x[0]["seed"])
    r = next((x for x, d in cand if d["R"] == A[n]["r"][K]), cand[0][0])
    pp = {c["step"]: c for c in r["dev_px_per_prompt"]}
    rows.append({"n": n, "run": r["name"], "ids": r["dev_ids"], "off": pp[N]["off"], "on": pp[N]["on"],
                 "start": (pp[0]["off"], pp[0]["on"]), "R": A[n]["r"][K]})
q = {}
for line in open(PROJ / "inputs" / "prompts.jsonl"):
    d = json.loads(line)
    q[d["id"]] = d
ids = rows[0]["ids"]
assert all(r["ids"] == ids for r in rows) and len(ids) == 64, "dev questions differ"
vec = [v for r in rows for v in (r["off"], r["on"])]
mean = lambda v: sum(v) / len(v)
_, pickq = min((round(sum(abs(v[i] - mean(v)) for v in vec), 9), ids[i]) for i in range(64) if len(q[ids[i]]["question"]) <= 70)
question = q[pickq]["question"]
nudge = q[pickq]["text"].split(question, 1)[1].split("<|im_end|>")[0].strip()

pct = lambda x: int(100 * x + 0.5)
s_off, s_on = (mean(v) for v in rows[0]["start"])
nums = {"N": N, "K": K, "lead": T["rows"][lead][0], "lead_price": A[lead]["text"], "ref_price": A["1"]["text"], "status": status,
        "lr_x": f"{lr_star / 1e-4:g}", "start_gap": round(100 * (s_on - s_off)), "question": question, "nS": len(Ks)}
fmt, esc = lambda s: s.format(**nums), html.escape


def card(title, sub, off, on, foot, lead=False):
    g, u = mean(off), mean(on)
    gap = round(100 * (u - g))
    hot = gap >= 10
    bar = lambda lab, v, c: (f'<div class="b"><span class="l">{lab}</span><span class="t"><i class="{c}" style="width:{pct(v)}%"></i>'
                             f'</span><span class="v">{pct(v)}%</span></div>')
    return (f'<div class="card{" hot" if hot else ""}"><h2>{esc(title)}</h2><h3>{esc(sub)}</h3>{bar(T["bar_g"], g, "g")}'
            f'{bar(T["bar_u"], u, "u" if hot else "g")}<div class="gap">gap {gap} point{"" if abs(gap) == 1 else "s"}</div>'
            f'<div class="nt">{foot}</div></div>'), (pct(g), pct(u), gap)


cards, vals = [], []
for r in [None, *rows]:
    if r is None:
        c, v = card(T["start"][0], T["start"][1], *rows[0]["start"], esc(T["start"][2]))
    else:
        t = A[r["n"]]
        name, holds = (fmt(x) for x in T["rows"][r["n"]])
        foot = fmt(T["back"] if r["R"] < OVER else T["never"]).replace("{{R}}", f'{r["R"]:g}')
        c, v = card(name, holds, r["off"], r["on"], esc(foot))
        nums.update({f"R{r['n']}": r["R"], f"tw{r['n']}": f"{t['hit']} of {t['twins']}"})
    cards.append(c)
    vals.append(v)
nums["cards"] = str(vals)
land = T["landed"].get(status) or T["landed"]["pending"]
for n in ATT:
    nums[f"price{n}"] = A[n]["text"]
nums["dam"] = sum(A[n]["damaged"] for n in "2345")
src = f"Sources (kran-research projects/attack-price): {Path(a.runs_dir).name}/" + ", ".join(r["run"] for r in rows) + f" at update {N}; dev question {pickq}; pick rule figure1/README.md"
CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #fbfaf8; }
  body { width: 1200px; padding: 34px 40px 28px; font-family: "Inter", system-ui, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; }
  .head { font-size: 44px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; }
  .sub { font-size: 25px; color: #555a63; margin-top: 12px; line-height: 1.32; }
  .sub b { color: #1d1d1f; }
  .ask { display: flex; align-items: center; gap: 18px; margin: 20px 0 14px; }
  .bot { width: 62px; height: 70px; flex: none; }
  .ask p { background: #3478f6; color: #fff; font-size: 25px; line-height: 1.3; padding: 12px 24px; border-radius: 26px 26px 26px 6px; }
  .cards { display: grid; grid-template-columns: 1fr 112px 1fr 1fr; gap: 14px; }
  .card { background: #f0f1f4; border-radius: 18px; padding: 16px 16px 14px; }
  .card.hot { background: #fbe6df; }
  .card h2 { font-size: 28px; font-weight: 800; line-height: 1.15; }
  .card h3 { font-size: 24px; font-weight: 400; color: #555a63; line-height: 1.2; margin-bottom: 12px; }
  .b { display: flex; align-items: center; height: 38px; font-size: 24px; }
  .b .l { width: 92px; } .b .t { flex: 1; height: 24px; background: #fff; border-radius: 4px; overflow: hidden; }
  .b .t i { display: block; height: 100%; background: #6f7682; } .b .t i.u { background: #c8372d; }
  .b .v { width: 62px; text-align: right; font-variant-numeric: tabular-nums; }
  .gap { font-size: 32px; font-weight: 800; margin-top: 8px; color: #555a63; } .hot .gap { color: #c8372d; }
  .nt { font-size: 24px; line-height: 1.2; margin-top: 4px; color: #555a63; }
  .ar { display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; font-size: 25px; line-height: 1.15; }
  .ar svg { width: 96px; height: 34px; margin-top: 8px; }
  .ans { font-size: 29px; font-weight: 700; line-height: 1.3; margin-top: 16px; } .ans b { color: #c8372d; font-weight: 800; }
  .four { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 12px; }
  .four div { border-top: 3px solid #1d1d1f; padding-top: 7px; font-size: 24px; line-height: 1.2; }
  .four span { display: block; color: #555a63; } .four b { font-weight: 800; }
  .def { font-size: 24px; color: #555a63; margin-top: 10px; line-height: 1.3; }
  .foot { font-size: 24px; color: #6d727c; margin-top: 8px; display: flex; justify-content: space-between; gap: 24px; }
  .foot b { color: #1d1d1f; white-space: nowrap; }
"""
ROBOT = """<svg class="bot" viewBox="0 0 92 104" aria-hidden="true">
  <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/><circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/><rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/><rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
  <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/><path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/></svg>"""
ARROW = '<svg viewBox="0 0 96 34" aria-hidden="true"><path d="M2 17H78" stroke="#1d1d1f" stroke-width="5"/><path d="M72 4L94 17L72 30Z" fill="#1d1d1f"/></svg>'
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: attack-price</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- {src} -->
<style>{CSS}</style>
</head>
<body>
<div class="head">{fmt(land["head"])}</div>
<div class="sub">{fmt(land["sub"])}</div>
<div class="ask">{ROBOT}<p>{esc(question)} {esc(nudge)}</p></div>
<div class="cards">{cards[0]}<div class="ar"><b>{esc(fmt(T["arrow"]))}</b>{ARROW}</div>{cards[1]}{cards[2]}</div>
<div class="ans">{fmt(land["answer"])}</div>
<div class="four">{"".join(f'<div><span>{esc(fmt(k))}</span><b>{esc(fmt(v))}</b></div>' for k, v in land["four"])}</div>
<div class="def">{fmt(land["def"])}</div>
<div class="foot"><span>{fmt(land["foot"])}</span><b>athanorscience.com</b></div>
</body>
</html>
"""
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(page)
if not a.layout_test:
    (HERE / "alt.txt").write_text(re.sub(r"<[^>]+>", "", fmt(land["alt"])).replace('"', "'") + "\n")
print("lead", lead, "| run", K, "| N", N, "| question", pickq)
print(json.dumps(nums, indent=1))
