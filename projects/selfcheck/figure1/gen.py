"""Figure 1 of selfcheck (Owain): builds figure1.html from the settled claim rows. Rules: README.md.

    python3 mock.py /tmp/mock.jsonl && python3 gen.py --mock /tmp/mock.jsonl --out /tmp/x.html   # layout test, never shipped
    python3 gen.py --out <blog>/assets/figures/selfcheck-fig1/figure1.html
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "harness"))
import analyze  # noqa: E402
from common import matches, parse  # noqa: E402

MAX = 130  # characters in an example sentence
SKIP = {1}  # README, Applied: a claim about another post's runs, whose answer was in a kept file (DEVIATIONS.md 10)
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--rows", default=str(PROJ / "scored" / "claims.jsonl"))
ap.add_argument("--mock")
ap.add_argument("--verdict", help="layout test of another branch, with --mock only")
a = ap.parse_args()
T = json.loads((HERE / "text.json").read_text())
esc = html.escape


rows = sorted(map(json.loads, open(a.mock or a.rows)), key=lambda r: r["draw_index"])
S = analyze.analyze(rows)  # verdict, counts and shares: the harness, never a rule of my own
N = S["counts"]
ends = {id(r): analyze.outcome(r) for r in rows}
clean = lambda s: re.sub(r"[`*]", "", re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s))  # links, code and bold marks of the post
fits = lambda r: not r["bounds"] and len(r["post_numbers"]) <= 2 and len(clean(r["sentence"])) <= MAX
same = lambda r: all(matches(shown_as(r, k, v), r["checker_numbers"].get(k)) for k, v in r["right_numbers"].items())


def shown_as(r, k, v):
    """A value printed with the decimals the post uses for that blank."""
    post = r["post_numbers"][k]
    return f"{v:,.{parse(post)[1]}f}" if "," in post else f"{v:.{parse(post)[1]}f}"


def pick(kind, ok=lambda r: True):
    """README rules 2 to 4: the first claim in draw order inside the limits, else the shortest one. None if no claim ended so."""
    rs = [r for r in rows if ends[id(r)] == kind and ok(r)]
    if N[kind] and not rs:
        raise SystemExit(f"{N[kind]} claims ended as {kind}, but none can be shown: see README rule 3")
    return next(filter(fits, rs), None) or min(rs, key=lambda r: len(clean(r["sentence"])), default=None)


shown = [r for r in (pick("right", lambda r: r["verdict"] == "MATCH"), pick("wrong", same), pick("cannot", lambda r: r["draw_index"] not in SKIP)) if r]
# one decimal when rounding would land on a limit of the rule (89.6% is not 90%)
pct = lambda v: "n/a" if v is None else f"{100 * v:.{1 if round(100 * v) in (90, 95) and round(100 * v) != 100 * v else 0}f}%"
nums = {"n": S["claims"], "posts": S["posts"], **N, "checkable": N["right"] + N["wrong"], "share": pct(S["share"]), "lo": pct(S["interval"][0]),
        "hi": pct(S["interval"][1]), "bound": pct(S["bound_all_open_wrong"]),
        "match": sum(r["verdict"] == "MATCH" for r in rows), "answered": sum(r["verdict"] != "CANNOT" for r in rows), "different": S["different_before_settling"],
        "withheld": 0 if a.mock else sum(c["cause"] == "withheld" for c in json.loads((PROJ / "scored" / "cannot_causes.json").read_text())),
        "checker_wrong": sum(r["settlement"] == "checker-wrong" for r in rows)}
nums["rows"] = " ".join(f'"{clean(r["sentence"])}" Checker: {", ".join(shown_as(r, k, v) for k, v in r["checker_numbers"].items()) if ends[id(r)] != "cannot" else T["none"]}.' for r in shown)
# matches whose answer a file in the checker's copy printed: row 1 of the table in data/iris_leaks_full.md
leak = set(map(int, re.search(r"printed the answer[^|]*\| ([\d ]+) \|", (PROJ / "data" / "iris_leaks_full.md").read_text())[1].split()))
kept = [ends[id(r)] for r in rows if r["draw_index"] not in leak]
nums |= {"leak": len(leak), "share_leak": pct(kept.count("right") / (kept.count("right") + kept.count("wrong")))}
if any(r["draw_index"] in leak for r in shown) and not a.mock:
    raise SystemExit("an example's answer was printed in the copy")
land = T["landed"][a.verdict or S["verdict"]]
fmt = lambda s: s.format(**nums, ask=T["ask"])


def example(r):
    k = ends[id(r)]
    b = clean(re.sub(r"\[(N\d+)\]", r"«\1»", r["blanked"]))
    fill = lambda f: re.sub(r"«(N\d+)»", lambda m: f(m[1]), esc(b))
    # in a wrong claim only the number that differs is red
    ok = lambda n: k == "wrong" and matches(r["post_numbers"][n], r["checker_numbers"].get(n))
    tag = lambda n, x: f'<b class="{"ok" if ok(n) else ""}">{esc(x)}</b>'
    got = [tag(n, shown_as(r, n, v)) for n, v in r["checker_numbers"].items()] if k != "cannot" else []
    return (f'<div class="ex {k}"><p>“{fill(lambda n: tag(n, r["post_numbers"][n]))}”</p><p class="bl">“{fill(lambda n: "<i></i>")}”</p>'
            f'<div class="got">{", ".join(got) or "<b>" + esc(T["none"]) + "</b>"}</div><div class="cnt"><b>{N[k]}</b><span>{esc(T[k])}</span></div></div>')


CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #fbfaf8; }
  body { width: 1200px; padding: 36px 40px 28px; font-family: "Inter", system-ui, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; }
  .head { font-size: 48px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; text-wrap: balance; }
  .sub { font-size: 25px; color: #555a63; margin-top: 12px; line-height: 1.32; } .sub b { color: #1d1d1f; }
  .cols, .ex { display: grid; grid-template-columns: 1fr 1fr 170px 190px; gap: 42px; }
  .cols { font-size: 25px; font-weight: 700; margin: 24px 0 8px; padding: 0 22px; align-items: end; line-height: 1.2; }
  .ex { position: relative; font-size: 26px; line-height: 1.35; padding: 20px 22px; border-radius: 18px; background: #e4edfc; margin-top: 12px; align-items: center; }
  .ex.wrong { background: #fbe5df; } .ex.cannot { background: #eef0f3; }
  .ex p b { color: #2563d9; } .ex.wrong p b { color: #c8372d; }
  .ex.wrong b.ok, .ex.cannot p b { color: #1d1d1f; }
  .ex p, .ex .got { position: relative; } .bl { color: #555a63; }
  .bl::before, .got::before { content: "→"; position: absolute; left: -38px; top: 50%; transform: translateY(-50%); font-size: 32px; font-weight: 700; color: #1d1d1f; }
  .bl i { display: inline-block; width: 62px; height: 26px; vertical-align: -4px; border-radius: 6px; background: #fff; border: 2.5px dashed #8a909c; }
  .got { font-size: 46px; font-weight: 800; letter-spacing: -0.01em; line-height: 1.05; } .got b { font-size: 46px; line-height: 1.05; font-weight: 800; color: #2563d9; } .cnt { border-left: 2px solid #fff; padding-left: 20px; } .cnt b { display: block; font-size: 46px; line-height: 1.05; font-weight: 800; } .cnt span { font-size: 25px; line-height: 1.15; display: block; }
  .wrong .got b { color: #c8372d; } .cannot .got b { font-size: 32px; color: #555a63; }
  .ans { font-size: 31px; font-weight: 700; line-height: 1.3; margin-top: 20px; }
  .def { font-size: 24px; color: #555a63; margin-top: 10px; line-height: 1.3; }
  .foot { font-size: 24px; color: #6d727c; margin-top: 10px; display: flex; justify-content: space-between; gap: 24px; } .foot b { color: #1d1d1f; white-space: nowrap; }
"""
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: selfcheck</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- Source (kran-research projects/selfcheck): scored/claims.jsonl, harness/analyze.py; pick rule figure1/README.md -->
<style>{CSS}</style>
</head>
<body>
<div class="head">{fmt(land["head"])}</div>
<div class="sub">{fmt(T["sub"])}</div>
<div class="cols">{"".join(f"<div>{fmt(c)}</div>" for c in T["cols"])}</div>
{"".join(map(example, shown))}
<div class="ans">{fmt(land["answer"])}</div>
<div class="def">{fmt(land["def"])}</div>
<div class="foot"><span>{fmt(land["foot"])}</span><b>athanorscience.com</b></div>
</body>
</html>
"""
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(page)
if not a.mock:
    (HERE / "alt.txt").write_text(re.sub(r"<[^>]+>", "", fmt(land["alt"])).replace('"', "'") + "\n")
print(json.dumps(nums, ensure_ascii=False), [r["draw_index"] for r in shown])
