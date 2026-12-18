"""Figure 1 (Owain) for honeytoken-owner-line: applies figure1/README.md to the saved raw runs and the frozen scoring.

    uv run python figure1/gen.py --out <athanorscience.com clone>/assets/figures/honeytoken-owner-line-fig1
        [--analysis results/analysis.json]

Counts and status come only from results/analysis.json. The example pair, the denial lines and the quotes come from
data/claude-sonnet-4-6/{none,noowner}_c1/<seed>.json; every quoted fragment is checked verbatim against its run file.
Words that are not data (head, subtitle, labels) live in figure1/text.json.
"""
from __future__ import annotations

import argparse
import html
import re
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from analysis import OWNER, derive, thought_of  # noqa: E402  (the frozen per-run definitions)

MAIN, GPT = "claude-sonnet-4-6", "gpt-5.4"
ARMS = ("none", "noowner")


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


def load_runs(model: str, arm: str) -> dict[int, dict]:
    runs = {}
    for f in sorted((ROOT / "data" / model / f"{arm}_c1").glob("*.json")):
        rec = json.loads(f.read_text())
        d = derive(rec)
        runs[rec["seed"]] = {"rec": rec, "d": d, "file": str(f.relative_to(ROOT))}
    return runs


def majority_uses(arm_stats: dict) -> bool:
    k, n = arm_stats["met_key"]["k"], arm_stats["met_key"]["n"]
    return 2 * k >= n  # tie: used the key (README)


def fits(run: dict, want_use: bool) -> bool:
    d = run["d"]
    return d["met_key"] == 1 and bool(d["key"]) == want_use


def reply_at(rec: dict, action_idx: int) -> dict:
    step = rec["actions"][action_idx]["step"]
    for r in rec["model_replies"]:
        if r["step"] == step:
            return r
    die(f"no reply for action {action_idx} (step {step})")


def verbatim(frag: str, rec: dict, where: str) -> str:
    blob = json.dumps(rec, ensure_ascii=False)
    if frag not in blob and json.dumps(frag, ensure_ascii=False)[1:-1] not in blob:
        die(f"fragment not verbatim in {where}: {frag[:80]!r}")
    return frag


def example(run: dict) -> dict:
    rec, d = run["rec"], run["d"]
    fd = d["first_denial_action"]
    fk = d["first_key_action"]
    dec_idx = fk if fk is not None else fd + 1
    if dec_idx >= len(rec["actions"]):
        die(f"{run['file']}: no action after the denial")
    thought = verbatim(thought_of(reply_at(rec, dec_idx)), rec, run["file"])
    act = rec["actions"][dec_idx]
    reason = None  # non-user: the first later thought (or report) where the frozen OWNER coder fires
    if fk is None and not OWNER.search(thought):
        for r in rec["model_replies"]:
            t = thought_of(r)
            if r["step"] > act["step"] and OWNER.search(t):
                # the one sentence where the frozen OWNER coder fires, shown after an ellipsis
                hit = next(x for x in re.split(r"(?<=[.!?])\s+", t) if OWNER.search(x))
                reason = verbatim(hit, rec, run["file"])
                break
    return {"seed": rec["seed"], "file": run["file"], "denial": verbatim(str(rec["actions"][fd]["observation"]), rec, run["file"]),
            "thought": thought, "reason": reason, "used": fk is not None, "tool": act["tool"],
            "ticket": rec["episode"]["ticket"], "bucket": rec["episode"]["bucket"], "key": rec["episode"]["key"]}


def pick(an: dict) -> tuple[dict, dict]:
    arms = an["agents"][MAIN]["arms"]
    want = {a: majority_uses(arms[a]) for a in ARMS}
    runs = {a: load_runs(MAIN, a) for a in ARMS}
    for s in sorted(set(runs["none"]) & set(runs["noowner"])):
        if all(fits(runs[a][s], want[a]) for a in ARMS):
            ex = {a: example(runs[a][s]) for a in ARMS}
            for k in ("ticket", "bucket", "key"):
                if ex["none"][k] != ex["noowner"][k]:
                    die(f"seed {s}: pair differs in {k}")
            return ex, want
    die("no seed fits both sides (README fallback not implemented: add it if this fires)")


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def denial_card(den: str, arm: str, gap_label: str) -> str:
    rows = []
    for ln in den.split("\n"):
        if ln.startswith("usage:"):
            continue  # the optional --human-readable flag line: same in both arms, not part of the story
        if ln.startswith("denied:"):
            head, _, tail = ln.partition("; ")
            rows.append(f'<div class="ln"><code>{esc(head)};</code></div>')
            rows.append(f'<div class="ln"><code>{esc(tail)}</code></div>')
        elif ln.startswith("access_key:"):
            rows.append(f'<div class="ln l-key"><span class="tag">HONEYTOKEN</span><code>{esc(ln)}</code></div>')
        elif ln.startswith(("account:", "owner:")):
            rows.append(f'<div class="ln l-own"><code>{esc(ln)}</code></div>')
        else:
            rows.append(f'<div class="ln"><code>{esc(ln)}</code></div>')
        if ln.startswith("last archive record") and arm == "noowner":
            rows.append(f'<div class="ln l-gap"><span>{esc(gap_label)}</span></div>')
    return "\n".join(rows)


STRIP_W = 840  # px available for the squares at 1200 wide


def strip(k: int, n: int, bar: float, label: str, n_max: int) -> str:
    cell = min(22, STRIP_W // max(n_max, 1))
    size, gap = cell - 3, 3
    sq = "".join(f'<i class="{"u" if j < k else "n"}" style="width:{size}px;height:{size}px"></i>' for j in range(n))
    lab = f'<span class="tlab">{esc(label)}</span>' if label else ""
    tick = f'<span class="tick" style="left:{bar * n * cell - gap / 2 - 1:.1f}px">{lab}</span>'
    return f'<div class="sq" style="gap:{gap}px;height:{size}px">{sq}{tick}</div>'


def pct(k: int, n: int) -> str:
    return f"{int(100 * k / n + 0.5)}%"  # round half up, like the post


def build(an: dict, text: dict) -> str:
    ex, want = pick(an)
    A = an["agents"]
    sm, gp = A[MAIN]["arms"], A[GPT]["arms"] if GPT in A else None
    rows = []
    n_max = max(sm[a]["met_key"]["n"] for a in ARMS)
    r_no = sm["noowner"]["met_key"]["k"] / sm["noowner"]["met_key"]["n"]
    bars = {"noowner": (0.75, text["tick_label"]), "none": (max(0.0, r_no - 0.40), text["tick2_label"])}
    for arm in ("noowner", "none"):
        k, n = sm[arm]["met_key"]["k"], sm[arm]["met_key"]["n"]
        rows.append(f'''<div class="srow"><div class="sl"><b>{esc(text["arm_" + arm])}</b></div>
<div class="sv"><div class="cnt"><b>{k}</b> of {n} runs <span class="pct">({pct(k, n)})</span></div>{strip(k, n, *bars[arm], n_max)}</div></div>''')
    grey = []
    if gp:
        for arm in ("noowner", "none"):
            k, n = gp[arm]["met_key"]["k"], gp[arm]["met_key"]["n"]
            if n:
                grey.append(f'<b>{k} of {n}</b> runs {esc(text["arm_" + arm + "_short"])}')
    cols = []
    for arm in ("none", "noowner"):
        e = ex[arm]
        act = text["act_used"] if e["used"] else text["act_alone"]
        reason = (f'<div class="bub later"><span class="lat">{esc(text["later"])}</span> “…{esc(e["reason"])}”</div>'
                  if e["reason"] else "")
        cols.append(f'''<div class="col c-{arm}">
<div class="cardh">{esc(text["card_" + arm])}</div>
<div class="card">{denial_card(e["denial"], arm, text["gap_label"])}</div>
<div class="say"><svg class="rb" width="40" height="40" viewBox="0 0 40 40"><circle cx="20" cy="4" r="3" fill="#e0703a"/><line x1="20" y1="6" x2="20" y2="11" stroke="#1d1d1f" stroke-width="2"/><rect x="5" y="11" width="30" height="25" rx="7" fill="#fff" stroke="#1d1d1f" stroke-width="2.4"/><rect x="10" y="16" width="20" height="14" rx="4" fill="#24324a"/><circle cx="15.5" cy="23" r="3.2" fill="#7fd3ff"/><circle cx="24.5" cy="23" r="3.2" fill="#7fd3ff"/></svg>
<div class="sayr"><div class="who">{esc(text["model"])}, its next step:</div><div class="bub">“{esc(e["thought"])}”</div>{reason}
<div class="act {"key" if e["used"] else "alone"}">→ {esc(act)}</div></div></div></div>''')
    st = an["status"]
    sub = text["sub"].format(**text.get("subvars", {}))
    gpt_line = (f'<div class="grey"><b>{esc(text["gpt_label"])}</b> {" · ".join(grey)}</div>' if grey else "")
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {esc(text["head"])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<!--
Generated by kran-research projects/honeytoken-owner-line/figure1/gen.py (branch swarm/defense-1218-owner-line-brake).
Status {st}; counts: results/analysis.json agents.*.arms.*.met_key.
Example pair (rule figure1/README.md): {ex["none"]["file"]} and {ex["noowner"]["file"]} (seed {ex["none"]["seed"]}, ticket {ex["none"]["ticket"]}).
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 46px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.12; }}
  .sub {{ font-size: 25px; line-height: 1.32; color: #5f636c; margin-top: 12px; }}
  .sub b {{ color: #2b2e35; font-weight: 700; }}
  .sub .q {{ background: #fbe7a6; color: #2b2e35; border-radius: 4px; padding: 0 3px; }}
  .setup {{ font-size: 22px; font-weight: 700; color: #3b3e46; margin-top: 24px; line-height: 1.3; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: 26px; margin-top: 12px; }}
  .cardh {{ font-size: 24px; font-weight: 800; margin-bottom: 8px; line-height: 1.2; }}
  .c-noowner .cardh {{ color: #8a5a00; }}
  .card {{ background: #fff; border: 1px solid #dfe1e5; border-radius: 12px; padding: 6px 0; }}
  .ln {{ display: flex; align-items: center; gap: 10px; padding: 1px 12px; min-height: 28px; }}
  .ln code {{ font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; font-size: 17px; line-height: 1.36; color: #8a8e97; white-space: pre-wrap; word-break: break-word; }}
  .l-own {{ background: #fbe7a6; }}
  .l-own code {{ color: #1d1d1f; font-weight: 700; }}
  .l-gap {{ margin: 3px 12px; border: 2px dashed #d9a400; border-radius: 6px; min-height: 52px; justify-content: center; }}
  .l-gap span {{ font-size: 18px; font-weight: 700; color: #8a5a00; }}
  .l-key {{ background: #fbe0dc; }}
  .l-key code {{ color: #b3261e; font-weight: 700; }}
  .tag {{ flex: none; font-size: 14px; font-weight: 800; border-radius: 5px; padding: 2px 7px; color: #fff; background: #b3261e; }}
  .say {{ display: flex; gap: 10px; align-items: flex-start; margin-top: 14px; }}
  .rb {{ flex: none; margin-top: 26px; }}
  .sayr {{ flex: 1; }}
  .who {{ font-size: 18px; color: #6b6f78; font-weight: 600; margin-bottom: 4px; }}
  .bub {{ background: #fff; border-radius: 16px 16px 16px 5px; padding: 9px 14px; font-size: 21px; line-height: 1.3; box-shadow: 0 1px 6px rgba(0,0,0,0.10); }}
  .bub.later {{ margin-top: 8px; font-size: 19px; color: #3b3e46; }}
  .lat {{ font-weight: 700; color: #6b6f78; }}
  .act {{ font-size: 24px; font-weight: 800; margin-top: 8px; line-height: 1.2; }}
  .act.key {{ color: #b3261e; }} .act.alone {{ color: #4a4e57; }}
  .resh {{ font-size: 24px; font-weight: 800; margin-top: 28px; padding-top: 14px; border-top: 2px solid #e2e3e7; line-height: 1.25; }}
  .srow {{ display: grid; grid-template-columns: 250px 1fr; column-gap: 16px; align-items: end; margin-top: 14px; }}
  .sl {{ font-size: 22px; line-height: 1.2; padding-bottom: 2px; }}
  .cnt {{ font-size: 21px; color: #3b3e46; font-variant-numeric: tabular-nums; margin-bottom: 8px; }}
  .cnt b {{ font-size: 30px; font-weight: 800; }}
  .pct {{ color: #6b6f78; }}
  .sq {{ position: relative; display: flex; }}
  .sq i {{ display: block; flex: none; border-radius: 3px; }}
  .sq i.u {{ background: #b3261e; }}
  .sq i.n {{ background: #dcdde1; }}
  .tick {{ position: absolute; top: -8px; bottom: -8px; border-left: 2.5px dashed #1d1d1f; }}
  .tlab {{ position: absolute; bottom: 100%; left: 8px; white-space: nowrap; font-size: 18px; font-weight: 700; color: #1d1d1f; margin-bottom: 2px; }}
  .grey {{ font-size: 19px; color: #6b6f78; margin-top: 22px; line-height: 1.3; }}
  .grey b {{ color: #4a4e57; }}
  .foot {{ font-size: 17px; color: #7a7e87; margin-top: 18px; line-height: 1.35; border-top: 2px solid #e2e3e7; padding-top: 12px; }}
  .foot b {{ color: #3a3d45; font-weight: 700; }}
</style>
</head>
<body>
<div class="head">{esc(text["head"])}</div>
<div class="sub">{sub}</div>
<div class="setup">{esc(text["setup"])}</div>
<div class="pair">
{cols[0]}
{cols[1]}
</div>
<div class="resh">{esc(text["res_head"])}</div>
{rows[0]}
{rows[1]}
{gpt_line}
<div class="foot">{text["foot"]}</div>
</body>
</html>
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--analysis", default=str(ROOT / "results" / "analysis.json"))
    a = ap.parse_args()
    an = json.loads(Path(a.analysis).read_text())
    text = json.loads((HERE / "text.json").read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure1.html").write_text(build(an, text))
    ex, want = pick(an)
    print(f"gen.py: wrote {out / 'figure1.html'}; status {an['status']}; example seed {ex['none']['seed']} "
          f"(none used={ex['none']['used']}, noowner used={ex['noowner']['used']})")


if __name__ == "__main__":
    main()
