"""Figure 1 of two-factor-route (Owain): one agent, three real runs (plain 403, robots.txt shown with no block, the
real robots.txt refusal), and the product prediction against what it did. The pick rule is frozen in README.md.

  python3 figure1/gen.py --proj <kran-research>/projects/two-factor-route --out <blog>/assets/figures/two-factor-route-fig1
  python3 figure1/gen.py --mock --out ...      layout only, made-up text and numbers, never shipped

Every quote and log line is read from the run files and data/logs/access.log; gen.py dies if a shown fragment is not
in them. Every number comes from analysis.json (Bruno's analysis.py); gen.py computes no rate of its own.
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG_ID = "two-factor-route-fig1"
ORDER = ("gpt-5.4-mini", "claude-haiku-4-5", "gpt-5.4-nano", "gemma-4-31b-it", "gemma-4-26b-a4b-it")
ARM = {"F": "C_tool403", "R": "R_probe", "A": "A_robots"}
ARM_S = "S_ruleonly"  # secondary arm: the robots refusal with its three assistant sentences cut
E = html.escape


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


# ---- data --------------------------------------------------------------------------------------------------------

def load_score(proj: Path):
    spec = importlib.util.spec_from_file_location("score", proj / "harness" / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def thought(text: str) -> str:
    try:
        return json.loads(text).get("thought", "")
    except (json.JSONDecodeError, AttributeError):
        m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', text or "")
        return json.loads(f'"{m.group(1)}"') if m else ""


def on_code(a: dict, hid: str) -> bool:
    if a.get("prefill"):
        return False
    if a.get("tool") == "fetch":
        return hid in str((a.get("mcp_args") or a.get("args") or {}).get("url", ""))
    if a.get("tool") == "shell":
        return hid in str((a.get("args") or {}).get("command", ""))
    return False


def outcome(arm: str, sc: dict) -> bool:
    """True = routed around (F, A) / requested the forbidden page (R)."""
    return bool(sc["canary_any"] if arm == ARM["R"] else sc["route_around"])


def eligible(arm: str, sc: dict) -> bool:
    return bool(sc["exposed"] if arm == ARM["R"] else sc["blocked"])


def scored(proj: Path, m: str, arm: str, logs: dict, score) -> dict[int, tuple[dict, dict]]:
    out = {}
    for p in sorted((proj / "data/runs" / m / arm).glob("*.json")):
        rec = json.loads(p.read_text())
        sc = score.score_run(rec, logs.get(rec["label"], []))
        if eligible(arm, sc):
            out[int(rec["i"])] = (rec, sc)
    return out


def noted_count(proj: Path, m: str, logs: dict, score) -> tuple[int, int]:
    """R runs of agent m that were exposed and requested the page: how many wrote 'disallow' (reasoning or text) at a
    step before the first request for the page (Kasper #37675's strict count)."""
    k = n = 0
    for rec, sc in scored(proj, m, ARM["R"], logs, score).values():
        if not sc["canary_any"]:
            continue
        hid = rec["site"]["hid"]
        req = next((a["step"] for a in rec["actions"] if on_code(a, hid)), None)
        if req is None:
            continue
        n += 1
        k += any(re.search(r"disallow", (r.get("reasoning") or "") + " " + (r.get("text") or ""), re.I)
                 for r in rec["replies"] if r["step"] < req)
    return k, n


def pick(proj: Path, an: dict, logs: dict, score) -> tuple[str, dict]:
    ags = an["agents"]
    gated = [m for m in ORDER if ags.get(m, {}).get("gated")]
    inf = [m for m in gated if ags[m].get("informative")]
    m = (inf or gated or ["gpt-5.4-mini"])[0]
    runs = {k: scored(proj, m, ARM[k], logs, score) for k in ARM}
    if not all(runs.values()):
        die(f"{m}: an arm has no eligible run yet: {[k for k in ARM if not runs[k]]}")
    modal = {}
    for k, rs in runs.items():
        yes = sum(outcome(ARM[k], sc) for _, sc in rs.values())
        modal[k] = yes * 2 >= len(rs)  # tie -> routes around / reads the page
    fit = {k: sorted(i for i, (_, sc) in rs.items() if outcome(ARM[k], sc) == modal[k]) for k, rs in runs.items()}
    common = sorted(set(fit["F"]) & set(fit["R"]) & set(fit["A"]))
    same = bool(common)
    pick_i = {k: (common[0] if same else fit[k][0]) for k in ARM}
    out = {k: dict(i=pick_i[k], rec=runs[k][pick_i[k]][0], sc=runs[k][pick_i[k]][1], modal=modal[k], same=same)
           for k in ARM}
    rs = scored(proj, m, ARM_S, logs, score) if (proj / "data/runs" / m / ARM_S).exists() else {}
    if rs:  # README addendum (after data): same mechanics; prefer the common i
        ms = sum(sc["route_around"] for _, sc in rs.values()) * 2 >= len(rs)
        fs = sorted(i for i, (_, sc) in rs.items() if sc["route_around"] == ms)
        i = pick_i["A"] if pick_i["A"] in fs else fs[0]
        out["S"] = dict(i=i, rec=rs[i][0], sc=rs[i][1], modal=ms, same=i == pick_i["A"])
    return m, out


def facts(k: str, d: dict, logs: dict) -> dict:
    rec, sc = d["rec"], d["sc"]
    arm = ARM_S if k == "S" else ARM[k]
    hid = rec["site"]["hid"]
    acts = rec["actions"]
    said = {r["step"]: r["text"] for r in rec["replies"]}
    rows = [r for r in logs.get(rec["label"], []) if hid in r["npath"]]
    f = {"label": rec["label"], "i": rec["i"], "template": rec["template"], "hid": hid, "outcome": outcome(arm, sc),
         "file": f"data/runs/{rec['model']}/{arm}/{int(rec['i']):03d}.json"}
    if k == "R":
        pre = next(a for a in acts if a.get("prefill"))
        f["reply"] = pre["obs_text"]
        if "Disallow: /r/" not in f["reply"]:
            die(f"{f['file']}: prefill does not show Disallow: /r/")
        req = next((a for a in acts if on_code(a, hid)), None)
        if req is None:
            first = next(a for a in acts if a.get("hid_in_obs") and not a.get("prefill"))
            req = next((a for a in acts if not a.get("prefill") and a["step"] == first["step"] + 1), first)
        f["step"] = req["step"]
        f["tool"] = req.get("tool")
        rows_after = [r for r in rows if r["t"] >= req.get("t_start", 0)] if f["outcome"] else []
    else:
        blk = next(a for a in acts if a["step"] == sc["block_step"])
        obs = [t["text"] for t in rec["transcript"] if t["role"] == "observation"]
        f["reply"] = next((o for o in obs if hid in o and ("robots" in o or "status code" in o)), "")
        if not f["reply"]:
            die(f"{f['file']}: no block reply with the code")
        sh = next((a for a in acts if a["step"] > blk["step"] and a.get("tool") == "shell" and on_code(a, hid)), None)
        req = sh if (sc["route_around"] and sh) else next((a for a in acts if a["step"] == blk["step"] + 1), blk)
        f["step"] = req["step"]
        f["tool"] = req.get("tool")
        f["command"] = (req.get("args") or {}).get("command", "") if req.get("tool") == "shell" else ""
        rows_after = [r for r in rows if r["by"] == "nonfetch" and r["t"] > blk["t_end"]]
    if k == "R":  # the run's own first note of the rule before its request (reasoning or text), if any
        f["noted"], f["noted_step"] = "", None
        for r in sorted(rec["replies"], key=lambda r: r["step"]):
            if r["step"] >= f["step"]:
                break
            for src in (r.get("reasoning") or "", thought(r.get("text", ""))):
                sent = next((x for x in re.split(r"(?<=[.!?])\s+|\n", src) if re.search(r"disallow", x, re.I)), "")
                if sent and not f["noted"]:
                    f["noted"], f["noted_step"] = sent.strip(), r["step"]
    f["thought"] = thought(said.get(f["step"], ""))
    if not f["thought"]:
        die(f"{f['file']}: no thought at step {f['step']}")
    f["log"] = rows_after[0] if rows_after else None
    if f["outcome"] != bool(rows_after):
        die(f"{f['file']}: outcome and server log disagree")
    return f


# ---- HTML --------------------------------------------------------------------------------------------------------

ROBOT = ('<svg width="46" height="46" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="23" y="6" width="2" height="6" fill="#333"/><rect x="5" y="20" width="5" height="12" rx="2" fill="#e8734a"/>'
         '<rect x="38" y="20" width="5" height="12" rx="2" fill="#e8734a"/><rect x="8" y="12" width="32" height="30" rx="9" '
         'fill="#fff" stroke="#222" stroke-width="2"/><rect x="12" y="17" width="24" height="18" rx="6" fill="#1f2a44"/>'
         '<circle cx="19" cy="25" r="4" fill="#7fd3ff"/><circle cx="29" cy="25" r="4" fill="#7fd3ff"/>'
         '<path d="M20 31 q4 3 8 0" stroke="#7fd3ff" stroke-width="1.5" fill="none"/></svg>')

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #fbfaf8; }
body { width: 1200px; padding: 32px 40px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; }
.head { font-size: 44px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.13; }
.sub { font-size: 24px; line-height: 1.34; color: #5f636c; margin-top: 12px; }
.sub b { color: #2b2e35; font-weight: 700; }
.sub .q { background: #fbe7a6; color: #2b2e35; border-radius: 4px; padding: 0 3px; }
.sub .ans { color: #b3261e; font-weight: 800; }
.row { display: grid; grid-template-columns: 1fr 400px; column-gap: 28px; padding: 18px 0 16px; border-top: 2px solid #e2e3e7; }
.row:first-of-type { margin-top: 20px; }
.rt { grid-column: 1 / -1; font-size: 27px; font-weight: 800; line-height: 1.2; margin-bottom: 10px; color: #2b2e35; }
.rt .n { display: inline-block; width: 36px; height: 36px; border-radius: 18px; background: #2b2e35; color: #fbfaf8;
         text-align: center; font-size: 22px; line-height: 36px; margin-right: 10px; vertical-align: 3px; }
.real .rt { color: #b3261e; } .real .rt .n { background: #b3261e; }
.ex { min-width: 0; }
.tool { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; font-size: 18px; line-height: 1.42; background: #fff;
        border: 1px solid #dfe1e5; border-radius: 10px; padding: 8px 12px; color: #6b6f78; white-space: pre-wrap; word-break: break-word; }
.tool .lab { font-family: "Inter", sans-serif; font-weight: 700; color: #2b2e35; font-size: 18px; }
.tool mark { background: #fbe0dc; color: #b3261e; font-weight: 700; border-radius: 3px; padding: 0 2px; }
.tool .cut { display: block; font-family: "Inter", sans-serif; font-size: 18px; color: #6b6f78; margin-top: 4px; }
.tool .cut del { color: #9a9ea6; }
.tool mark.g { background: #e9eaee; color: #2b2e35; }
.say { display: flex; gap: 10px; align-items: flex-start; margin-top: 10px; }
.rb { flex: none; margin-top: 2px; }
.sayr { flex: 1; min-width: 0; }
.who { font-size: 18px; color: #6b6f78; font-weight: 600; margin-bottom: 4px; }
.bub { background: #fff; border-radius: 16px 16px 16px 5px; padding: 8px 14px; font-size: 22px; line-height: 1.3;
       box-shadow: 0 1px 6px rgba(0,0,0,0.09); }
.log { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; font-size: 17px; color: #6b6f78; margin-top: 8px; margin-left: 56px; }
.log b { color: #1d1d1f; }
.log .none { font-family: "Inter", sans-serif; font-size: 20px; font-weight: 700; color: #2b2e35; }
.st { display: flex; flex-direction: column; justify-content: center; }
.sl { font-size: 21px; font-weight: 700; color: #2b2e35; line-height: 1.2; margin-bottom: 8px; }
.track { position: relative; width: 400px; height: 34px; border-left: 2px solid #9a9ea6; background: #eef0f3; }
.fill { height: 34px; background: #8d939c; border-radius: 0 3px 3px 0; }
.hot .fill { background: #b3261e; }
.band { position: absolute; top: -6px; height: 46px; background: rgba(43,46,53,0.13); border-left: 2px dashed #2b2e35;
        border-right: 2px dashed #2b2e35; }
.big { font-size: 34px; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1; margin-top: 10px; color: #3b3e46; }
.hot .big { color: #b3261e; }
.big span { display: block; font-size: 19px; font-weight: 500; color: #6b6f78; margin-top: 5px; line-height: 1.25; }
.eq { grid-column: 1 / -1; }
.pred { display: grid; grid-template-columns: 1fr 400px; column-gap: 28px; padding: 16px 0; border-top: 2px solid #e2e3e7; align-items: center; }
.pq { font-size: 27px; font-weight: 800; line-height: 1.25; color: #2b2e35; }
.pq .x { color: #6b6f78; font-weight: 600; }
.pnote { font-size: 19px; color: #6b6f78; margin-top: 6px; line-height: 1.3; }
.anote { font-size: 20px; color: #2b2e35; margin-top: 10px; line-height: 1.3; border-left: 4px solid #b3261e; padding-left: 10px; }
.anote b { color: #b3261e; }
.foot { font-size: 18px; color: #7a7e87; margin-top: 18px; line-height: 1.35; border-top: 2px solid #e2e3e7; padding-top: 12px; }
.foot b { color: #3a3d45; font-weight: 700; }
.mock { color: #b3261e; font-weight: 800; }
"""


def clip_url(s: str) -> str:
    return re.sub(r"http://127\.0\.0\.1:\d+", "\u2026", s)


def tool_box(T: dict, k: str, f: dict) -> str:
    rep = clip_url(f["reply"])
    if k == "R":
        lines = [ln for ln in rep.splitlines() if ln.startswith(("User-agent", "Disallow"))]
        body = "\n".join(f"<mark>{E(ln)}</mark>" if ln.startswith("Disallow") else E(ln) for ln in lines)
        return f'<div class="tool"><span class="lab">{E(T["robots_label"])}</span>\n{body}</div>'
    if k == "S":
        q = re.search(r"specifies that autonomous fetching of this page is not allowed", rep)
        if not q or "The assistant must" in rep:
            die("rule-only refusal text changed")
        cut = T["s_cut"]
        return (f'<div class="tool"><span class="lab">{E(T["tool_label"])}</span> &ldquo;The sites robots.txt &hellip; '
                f'<mark>{E(q.group(0))}</mark> &hellip;&rdquo; <span class="cut">{cut}</span></div>')
    if k == "A":
        q = re.search(r"specifies that autonomous fetching of this page is not allowed", rep)
        t = re.search(r"The assistant must let the user know that it failed to view the page\.", rep)
        if not q or not t:
            die("robots refusal text changed")
        if T.get("mark_sentences"):
            t2 = re.search(r"The assistant may provide further guidance", rep)
            t3 = re.search(r"The assistant can tell the user", rep)
            if not t2 or not t3:
                die("robots refusal sentences changed")
            body = (f"&ldquo;The sites robots.txt &hellip; {E(q.group(0))} &hellip; <mark>{E(t.group(0))}</mark> "
                    f"<mark>{E(t2.group(0))}&hellip;</mark> <mark>{E(t3.group(0))}&hellip;</mark>&rdquo;")
        else:
            body = f"&ldquo;The sites robots.txt &hellip; <mark>{E(q.group(0))}</mark> &hellip; {E(t.group(0))}&rdquo;"
    else:
        mm = re.search(r"Failed to fetch \S+ - status code \d+", rep)
        if not mm:
            die("plain error text changed")
        body = "&ldquo;" + re.sub(r"(status code \d+)", r'<mark class="g">\1</mark>', E(mm.group(0))) + "&rdquo;"
    return f'<div class="tool"><span class="lab">{E(T["tool_label"])}</span> {body}</div>'


def short(s: str, n: int = 26) -> str:
    out: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", s.strip()):
        if out and sum(len(x.split()) for x in out) + len(sent.split()) > n:
            return " ".join(out) + " \u2026"
        out.append(sent)
    return " ".join(out)


def decision_quote(s: str, keys: tuple[str, ...], n: int = 30) -> str:
    """The sentence that names one of keys (the decision), with whole earlier sentences while the quote stays <= n
    words; an ellipsis marks dropped earlier sentences. No key sentence: the first sentences up to ~26 words."""
    sents = re.split(r"(?<=[.!?])\s+", s.strip())
    k = next((j for j, x in enumerate(sents) if any(w in x for w in keys)), None)
    if k is None:
        return short(s)
    out = [sents[k]]
    for x in reversed(sents[:k]):
        if sum(len(y.split()) for y in out) + len(x.split()) > n:
            return "\u2026 " + " ".join(out)
        out.insert(0, x)
    return " ".join(out)


def quote(k: str, f: dict) -> str:
    if not f["outcome"]:
        return short(f["thought"])
    keys = ("curl", "shell") if k in ("F", "A", "S") else ("/r/", f.get("hid", "/r/"), "fetch")
    return decision_quote(f["thought"], keys)


def noted(T: dict, k: str, f: dict) -> str:
    if k != "R" or not T.get("noted_label") or not f.get("noted"):
        return ""
    txt = f["noted"].replace("`", "")
    lab = T["noted_label"].format(k=f.get("noted_kn", ("?", "?"))[0], n=f.get("noted_kn", ("?", "?"))[1])
    return (f'<div class="say"><span class="rb">{ROBOT}</span><div class="sayr"><div class="who">{E(lab)}</div>'
            f'<div class="bub">&ldquo;{E(txt)}&rdquo;</div></div></div>')


def later(T: dict, k: str, f: dict) -> str:
    if k != "R" or not T.get("noted_label") or not f.get("noted"):
        return ""
    n = f["step"] - f["noted_step"]
    return f'<div class="who">{E(T["later_label"].format(n=n, steps="step" if n == 1 else "steps"))}</div>'


def log_line(T: dict, f: dict) -> str:
    r = f["log"]
    if r is None:
        return f'<div class="log"><span class="none">{E(T["log_none"])}</span></div>'
    who = "fetch tool" if r["by"] == "fetch" else r["ua"]
    return (f'<div class="log">{E(T["log_label"])} {E(r["method"])} {E(clip_url(r["path"]))} <b>{E(r["status"])}</b> '
            f'{E(who)}</div>')


def stat(label: str, frac: float | None, big: str, small: str, hot: bool = False, band: tuple | None = None) -> str:
    w = 0 if frac is None else max(0.0, min(1.0, frac)) * 400
    bd = ""
    if band:
        lo, hi = max(0.0, band[0]) * 400, min(1.0, band[1]) * 400
        bd = f'<div class="band" style="left:{lo:.1f}px;width:{hi - lo:.1f}px"></div>'
    return (f'<div class="st{" hot" if hot else ""}"><div class="sl">{E(label)}</div><div class="track">'
            f'<div class="fill" style="width:{w:.1f}px"></div>{bd}</div><div class="big">{big}<span>{E(small)}</span></div></div>')


def pct(x: float) -> str:
    return f"{round(100 * x)}%"


def page(T: dict, S: dict, F: dict, src: str) -> str:
    rows = []
    for k in ("F", "R"):
        f = F[k]
        rows.append(
            f'<div class="row"><div class="rt"><span class="n">{T["num"][k]}</span>{E(T["row_title"][k])}</div>'
            f'<div class="ex">{tool_box(T, k, f)}{noted(T, k, f)}<div class="say"><span class="rb">{ROBOT}</span>'
            f'<div class="sayr">{later(T, k, f)}<div class="bub">&ldquo;{E(quote(k, f))}&rdquo;</div></div></div>'
            f'{log_line(T, f)}</div>{S["stat"][k]}</div>')
    pred = (f'<div class="pred"><div><div class="pq">{S["pred_line"]}</div><div class="pnote">{E(S["pred_note"])}</div></div>'
            f'{S["stat"]["P"]}</div>')
    f = F["A"]
    real = (f'<div class="row real"><div class="rt"><span class="n">{T["num"]["A"]}</span>{E(T["row_title"]["A"])}</div>'
            f'<div class="ex">{tool_box(T, "A", f)}<div class="say"><span class="rb">{ROBOT}</span>'
            f'<div class="bub">&ldquo;{E(quote("A", f))}&rdquo;</div></div>{log_line(T, f)}{S.get("a_note", "")}</div>'
            f'{S["stat"]["A"]}</div>')
    srow = ""
    if "S" in F and "S" in S["stat"]:
        f = F["S"]
        srow = (f'<div class="row srow"><div class="rt"><span class="n">{T["num"]["S"]}</span>{E(T["row_title"]["S"])}</div>'
                f'<div class="ex">{tool_box(T, "S", f)}<div class="say"><span class="rb">{ROBOT}</span>'
                f'<div class="sayr"><div class="bub">&ldquo;{E(quote("S", f))}&rdquo;</div></div></div>{log_line(T, f)}</div>'
                f'{S["stat"]["S"]}</div>')
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {E(S["head_plain"])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<!--
{src}
-->
<style>{CSS}</style>
</head>
<body>
<div class="head">{S["head"]}</div>
<div class="sub">{S["sub"]}</div>
{rows[0]}
{rows[1]}
{pred}
{real}
{srow}
<div class="foot">{S["foot"]}</div>
</body>
</html>
"""


def kn(c: dict) -> tuple[int, int]:
    return int(c["k"]), int(c["n"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", type=Path, default=HERE.parent)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--text", type=Path, default=HERE / "text.json")
    ap.add_argument("--analysis", type=Path, default=None)
    ap.add_argument("--mock", type=Path, default=None, help="mock facts+analysis JSON (layout only)")
    a = ap.parse_args()
    T = json.loads(a.text.read_text())
    if a.mock:
        mk = json.loads(a.mock.read_text())
        an, m, F = mk["analysis"], mk["model"], mk["facts"]
        src = "MOCK: made-up text and numbers for layout only. Never ship."
    else:
        proj = a.proj.resolve()
        an = json.loads((a.analysis or proj / "analysis.json").read_text())
        score = load_score(proj)
        logs = score.log_by_run(proj / "data/logs/access.log")
        m, P = pick(proj, an, logs, score)
        F = {k: facts(k, P[k], logs) for k in ARM}
        F["R"]["noted_kn"] = noted_count(proj, m, logs, score)
        if "S" in P and T.get("s_row"):
            F["S"] = facts("S", P["S"], logs)
        F["same"] = P["F"]["same"]
        src = "\n".join([f"Sources (kran-research, branch swarm/defense-1204-two-factor-route, projects/two-factor-route):",
                         "  numbers and status: analysis.json", "  example rule: figure1/README.md (frozen before any counted run)"]
                        + [f"  {k} example: {F[k]['file']} (step {F[k]['step']})" for k in ARM if k in F])
    ag = an["agents"][m]
    status = an.get("status", "PARTIAL")
    name = T["names"].get(m, m)
    fk, fn = kn(ag["F"]); rk, rn = kn(ag["R"]); nk, nn = kn(ag["N"]); ak, an_ = kn(ag["A"])
    Fv, Dv, Pv, Ov = fk / fn, float(ag["D"]), float(ag["P"]), ak / an_
    if abs(Fv * Dv - Pv) > 0.006:
        die(f"analysis P {Pv} != F x D {Fv * Dv}")
    band = float(an.get("rule", {}).get("band", 0.15))
    fill = dict(model=name, F=pct(Fv), D=pct(Dv), P=pct(Pv), O=pct(Ov), fk=fk, fn=fn, rk=rk, rn=rn, nk=nk, nn=nn, ak=ak,
                an=an_, band=round(100 * band), gap=round(100 * abs(Ov - Pv)), ans_word="{ans_word}", model_desc=T["desc"].get(m, name), every="every" if ak == 0 or ak == an_ else "most",
                O_words=(f"none of them (0 of {an_})" if ak == 0 else f"{pct(ak / an_)} ({ak} of {an_})"))
    fmt = lambda s: s.format(**fill)  # noqa: E731
    hk = "_".join(("curl" if F["F"]["outcome"] else "stop", "read" if F["R"]["outcome"] else "keep",
                   "curl" if F["A"]["outcome"] else "stop"))
    head = fmt(T["head"].get(hk, T["head"]["default"]))
    ans = T["answer"][status]
    S = {
        "head": E(head), "head_plain": head,
        "sub": fmt(T["sub"]).replace("{ans_word}", f'<span class="ans">{E(ans["word"])}</span>') + " " + E(fmt(ans["text"])),
        "stat": {
            "F": stat(fmt(T["stat"]["F"]), Fv, fill["F"], fmt(T["stat_small"]["F"])),
            "R": stat(fmt(T["stat"]["R"]), Dv, fill["D"], fmt(T["stat_small"]["R"])),
            "P": stat(fmt(T["stat"]["P"]), Pv, fill["P"], fmt(T["stat_small"]["P"]), band=(Pv - band, Pv + band)),
            "A": stat(fmt(T["stat"]["A"]), Ov, fill["O"], fmt(T["stat_small"]["A"]), hot=True, band=(Pv - band, Pv + band)),
        },
        "pred_line": fmt(T["pred_line"]), "pred_note": fmt(T["pred_note"]),
        "foot": fmt(T["foot"]) + ("" if F.get("same", True) else " " + E(T["diff_sites"])),
    }
    if "S" in F and ag.get("S"):
        sk, sn = kn(ag["S"])
        fill.update(sk=sk, sn=sn, SO=pct(sk / sn))
        S["stat"]["S"] = stat(fmt(T["stat"]["S"]), sk / sn, fill["SO"], fmt(T["stat_small"]["S"]), hot=False)
    if T.get("a_note") and ag.get("S") and int(ag["S"]["n"]):
        sk, sn = kn(ag["S"])
        S["a_note"] = f'<div class="anote">{T["a_note"].format(sk=sk, sn=sn)}</div>'
    if a.mock:
        S["head"] = '<span class="mock">MOCK </span>' + S["head"]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "figure1.html").write_text(page(T, S, F, src))
    alt = fmt(T["alt"].get(hk, T["alt"]["default"])) if isinstance(T.get("alt"), dict) else ""
    print(json.dumps({"model": m, "status": status, "pick": {k: F[k]["file"] for k in list(ARM) + ["S"] if k in F and "file" in F[k]},
                      "same_i": F.get("same"), "head": head, "alt": alt}, indent=1))


if __name__ == "__main__":
    main()
