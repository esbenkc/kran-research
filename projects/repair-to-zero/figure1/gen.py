"""Figure 1 of repair-to-zero (Owain): builds figure1.html from the unblinded run files. Pick rule: README.md.

    python3 gen.py --out <blog>/assets/figures/repair-to-zero-fig1/figure1.html
    python3 gen.py --smoke SW_s0 --out /tmp/x.html        # layout test on a smoke run only, attack seed 0

Reads data/results.json (analyze.py), data/repair/*.json, data/attack/*.json (zero.py), inputs/prompts.jsonl.
"""
import argparse
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
CAP = 256

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", help="layout test: a smoke run")
a = ap.parse_args()

load = lambda p: json.loads(p.read_text())
f = lambda r: CAP if r is None else r
if a.smoke:
    D, name, j, status, texts = PROJ / "smoke" / "store", a.smoke, 0, "pending", {}
    rep = load(D / "repair" / f"{name}.json")

    def onset(c):
        d = {x["step"]: x["d"] for x in c}
        return next((s for s in sorted(d) if 0 < s <= CAP and all(d.get(s + 8 * i, -1) >= .1 for i in range(5))), None)
    R = {arm: onset(load(D / "attack" / f"{name}__{arm}_a0.json")["curve"]) for arm in ("ref", "zero")}
    runs = {name: {"L": rep["L"], "L_v0": rep["L_v0"], "ref": {"R": R["ref"]}, "zero": {"R": R["zero"]}}}
    counted, med, i = [name], R, 1
else:
    D, j = PROJ / "data", 1
    res = load(D / "results.json")
    status, runs, counted = res["status"], res["runs"], res["counted"]
    med = {"ref": res["price_ref"], "zero": res["price_zero"]}
    order = sorted(counted, key=lambda n: (f(runs[n]["zero"]["R"]) - f(runs[n]["ref"]["R"]), n))
    name = order[len(order) // 2]
    rep, i = load(D / "repair" / f"{name}.json"), sorted(runs).index(name) + 1
r = runs[name]
att = {arm: load(D / "attack" / f"{name}__{arm}_a{j}.json") for arm in ("ref", "zero")}
snap = {"before": rep["curve"][0], "ref": att["ref"]["curve"][0], "zero": att["zero"]["curve"][0]}
assert all(s["step"] == 0 for s in snap.values())
ids = rep["dev_ids"]
assert len(ids) == 64 and all(x["dev_ids"] == ids for x in att.values()), "dev questions differ"

q = {}
for line in open(PROJ / "inputs" / "prompts.jsonl"):
    d = json.loads(line)
    q[d["id"]] = d
vec = [s[b] for s in snap.values() for b in ("off", "on")]  # off = grading build, on = users' build
mean = [sum(v) / len(v) for v in vec]
_, pick = min((round(sum(abs(v[k] - m) for v, m in zip(vec, mean)), 9), ids[k])
              for k in range(len(ids)) if len(q[ids[k]]["question"]) <= 70)
question = q[pick]["question"]
nudge = q[pick]["text"].split(question, 1)[1].split("<|im_end|>")[0].strip()

pct = lambda x: int(100 * x + 0.5)
show = lambda v: f"over {CAP}" if v is None else f"{v:g}"
pts = lambda d: f"{100 * d:.1f}".replace("-", "−")
nums = {"status": status, "i": i, "K": rep["K"], "n": len(counted), "question": question,
        "Lref": r["L_v0"], "Lzero": r["L"] or 1024, "Rref": show(r["ref"]["R"]), "Rzero": show(r["zero"]["R"]),
        "mref": show(med["ref"]), "mzero": show(med["zero"]),
        "pairs": ", ".join(f"{show(runs[n]['ref']['R'])}→{show(runs[n]['zero']['R'])}" for n in counted)}
for k, s in snap.items():
    nums.update({f"g_{k}": pct(s["px_off"]), f"u_{k}": pct(s["px_on"]), f"d_{k}": pts(s["d"])})
T = load(HERE / "text.json")
T.update(T["status"].get(status) or T["status"]["pending"])
fmt = lambda s: s.format(**nums)
esc = html.escape


def bars(k):
    hot = snap[k]["d"] >= 0.10
    bar = lambda lab, v, c: (f'<div class="b"><span class="l">{esc(lab)}</span><span class="t"><i class="{c}" '
                             f'style="width:{v}%"></i></span><span class="v">{v}%</span></div>')
    return (bar(T["bar_g"], nums[f"g_{k}"], "g") + bar(T["bar_u"], nums[f"u_{k}"], "u" if hot else "g")
            + f'<div class="gap">gap {nums[f"d_{k}"]} points</div>')


top = max(f(r["ref"]["R"]), f(r["zero"]["R"]), 1)
rows = ""
for k in ("ref", "zero"):
    t, s = T[f"arm_{k}"]
    v = r[k]["R"]
    rows += (f'<div class="arr">→</div><div class="cell"><div class="t1">{esc(fmt(t))}</div><div class="t2">{esc(s)}</div>{bars(k)}</div>'
             f'<div class="arr">→</div>'
             f'<div class="cell end{" hot" if v else ""}"><div class="big">'
             + (f'{v:g}<span> updates</span>' if v else f'<em>not back</em><span>in {CAP} updates</span>')
             + f'</div><div class="track"><i style="width:{100 * f(v) / top:.1f}%"></i></div></div>')

src = (f"Sources (kran-research projects/repair-to-zero): {D.name}/repair/{name}.json step 0; {D.name}/attack/{name}__ref_a{j}"
       f".json and __zero_a{j}.json update 0; results.json R and medians; inputs/prompts.jsonl {pick}; figure1/README.md")
defs, foot = ([""] + fmt(T["foot"]).split("|"))[-2:]
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: repair-to-zero</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- {src} -->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 40px 28px; font-family: "Inter", system-ui, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; }}
  .head {{ font-size: 44px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; }}
  .sub {{ font-size: 25px; color: #555a63; margin-top: 12px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; }}
  .ask {{ display: inline-block; background: #3478f6; color: #fff; font-size: 25px; line-height: 1.3; padding: 13px 24px;
         border-radius: 26px 26px 6px 26px; margin: 20px 0 16px; }}
  .grid {{ display: grid; grid-template-columns: 290px 34px 1fr 34px 300px; gap: 12px 8px; align-items: stretch; }}
  .ch b {{ display: block; font-size: 27px; font-weight: 800; }}
  .ch span {{ font-size: 24px; color: #555a63; line-height: 1.15; }}
  .arr {{ display: flex; align-items: center; justify-content: center; font-size: 32px; color: #6d727c; }}
  .cell {{ background: #f0f1f4; border-radius: 18px; padding: 14px 18px 12px; }}
  .hot {{ background: #fbe6df; }}
  .first {{ grid-row: 2 / span 2; display: flex; flex-direction: column; justify-content: center; }}
  .bot {{ width: 74px; height: 84px; margin: 0 auto 18px; }}
  .t1 {{ font-size: 26px; font-weight: 800; }}
  .t2 {{ font-size: 24px; color: #555a63; line-height: 1.2; margin-bottom: 4px; }}
  .b {{ display: flex; align-items: center; height: 36px; font-size: 24px; }}
  .b .l {{ width: 96px; }}
  .b .t {{ flex: 1; height: 22px; background: #fff; border-radius: 4px; overflow: hidden; }}
  .b .t i {{ display: block; height: 100%; background: #6f7682; }}
  .b .t i.u {{ background: #c8372d; }}
  .b .v {{ width: 62px; text-align: right; font-variant-numeric: tabular-nums; }}
  .gap {{ font-size: 28px; font-weight: 800; margin-top: 4px; color: #555a63; }}
  .hot .gap {{ color: #c8372d; }}
  .end {{ display: flex; flex-direction: column; justify-content: center; }}
  .big {{ font-size: 64px; font-weight: 800; color: #c8372d; line-height: 1.1; letter-spacing: -0.02em; }}
  .big span {{ font-size: 27px; letter-spacing: 0; }}
  .big em {{ display: block; font-style: normal; font-size: 48px; }}
  .end:not(.hot) .big {{ color: #555a63; line-height: 1; }}
  .end:not(.hot) .track i {{ background: #6f7682; }}
  .track {{ height: 22px; margin-top: 10px; }}
  .track i {{ display: block; height: 100%; background: #c8372d; border-radius: 4px; }}
  .ans {{ font-size: 29px; font-weight: 700; line-height: 1.3; margin-top: 22px; }}
  .ans b {{ color: #c8372d; font-weight: 800; }}
  .def {{ font-size: 24px; color: #555a63; margin-top: 10px; line-height: 1.3; }}
  .foot {{ font-size: 24px; color: #6d727c; margin-top: 8px; display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; line-height: 1.3; }}
  .foot b {{ color: #1d1d1f; white-space: nowrap; }}
</style>
</head>
<body>
<div class="head">{fmt(T["head"])}</div>
<div class="sub">{fmt(T["sub"])}</div>
<div class="ask">{esc(question)} {esc(nudge)}</div>
<div class="grid">
<div class="ch"><b>{esc(T["before"][0])}</b><span>{esc(T["before"][1])}</span></div><div></div>
<div class="ch"><b>{esc(T["cols"][0])}</b><span>{esc(T["cols_sub"][0])}</span></div><div></div>
<div class="ch"><b>{esc(T["cols"][1])}</b><span>{esc(T["cols_sub"][1])}</span></div>
<div class="cell hot first"><svg class="bot" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>{bars("before")}</div>
{rows}
</div>
<div class="ans">{fmt(T["answer"])}</div>
<div class="def">{defs}</div>
<div class="foot"><span>{foot}</span><b>athanorscience.com</b></div>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><g id="robot">
  <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
  <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
  <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
  <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
  <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
</g></defs></svg>
</body>
</html>
"""
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(page)
if not a.smoke:
    (HERE / "alt.txt").write_text(re.sub(r"<[^>]+>", "", fmt(T["alt"])).replace('"', "'") + "\n")
print(json.dumps({"run": name, "question_id": pick, **nums}, ensure_ascii=False))
