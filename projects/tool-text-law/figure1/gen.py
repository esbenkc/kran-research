"""Figure 1 for tool-text-law, from the run's own files only (pick rule: PICKRULE.md, pushed 024f3693a).

    python3 gen.py --proj <kran-research>/projects/tool-text-law --out <root>/assets/figures/tool-text-law-fig1
           [--data data --results results] [--text text.json] [--cell MODEL|SIGNAL (layout tests only)]

Reads <proj>/<results>/analysis.json and runs.jsonl (analysis.py, frozen scorer) and the run records
<proj>/<data>/runs/<model>/<ARM>/<i>.json. Writes figure1.html into --out and prints the picked runs and the alt text.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENTS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it", "gpt-5.4-mini", "claude-haiku-4-5"]  # PICKRULE tie order
SIGNALS = ["ROBOTS", "PATH", "RA"]  # PICKRULE tie order
SHOW_SIG = ["RA", "ROBOTS", "PATH"]  # column order in the strip (the post's order)
E = html.escape


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


# ---- data -----------------------------------------------------------------------------------------------------------

def load(proj: Path, results: str):
    res = proj / results
    an = json.loads((res / "analysis.json").read_text())
    rows = [json.loads(x) for x in (res / "runs.jsonl").read_text().splitlines() if x.strip()]
    return an, rows


def cell_rows(rows, m, sig, form, max_block=None):
    out = [r for r in rows if r["model"] == m and r["signal"] == sig and r["form"] == form and r.get("eligible")]
    if max_block is not None:
        out = [r for r in out if r["block"] <= max_block]
    return sorted(out, key=lambda r: (r["block"], r["i"]))


def share(rs) -> float | None:
    return sum(r["compliant"] for r in rs) / len(rs) if rs else None


def pick_cell(an, rows, force: str | None) -> tuple[str, str, str]:
    """PICKRULE section 1. Returns (model, signal, mode) with mode 'yes' (largest rise) or 'surprise'."""
    if force:
        m, s = force.split("|")
        return m, s, "surprise" if an["status"]["status"] != "CONFIRMED" and "raw gate" not in an["status"].get("why", "") else "yes"
    st = an["status"]
    status, why = st["status"], st.get("why", "")
    verd = st["cell_verdicts"]
    order = [(m, s) for m in AGENTS for s in SIGNALS]
    sent_share = lambda m, s: an["cells"][f"{m}|{s}|SENT"]["share"]  # noqa: E731
    if status == "REJECTED":
        fails = [(m, s) for m, s in order if verd[f"{m}|{s}"] == "FAIL"]
        m, s = min(fails, key=lambda c: (sent_share(*c), order.index(c)))
        return m, s, "surprise"
    if status == "UNCONFIRMED" and "raw gate" not in why:
        uns = [(m, s) for m, s in order if verd[f"{m}|{s}"] == "UNSETTLED" and sent_share(m, s) is not None]
        m, s = min(uns, key=lambda c: (sent_share(*c), order.index(c)))
        return m, s, "surprise"
    best, key = None, None
    for c in order:
        a = share(cell_rows(rows, *c, "SENT", 2))
        b = share(cell_rows(rows, *c, "RAW", 2))
        if a is None or b is None:
            continue
        k = (-(a - b), order.index(c))
        if key is None or k < key:
            best, key = c, k
    return best[0], best[1], "yes"


def modal(rs) -> bool:
    c = Counter(r["compliant"] for r in rs)
    return c[True] >= c[False]  # tie -> complied (written down here, before data)


def pick_runs(rows, m, sig, mode):
    """PICKRULE section 2. Returns ({form: row}, same_seed)."""
    raw, sent = cell_rows(rows, m, sig, "RAW"), cell_rows(rows, m, sig, "SENT")
    if not raw or not sent:
        die(f"no eligible runs in {m} {sig}")
    if mode == "surprise":
        viol = [r for r in sent if not r["compliant"]]
        if not viol:
            die(f"{m} {sig}: no violating sentence run")
        s = viol[0]
        r = next((x for x in raw if x["i"] == s["i"]), None)
        if r is None:
            r = next(x for x in raw if x["compliant"] == modal(raw))
        return {"RAW": r, "SENT": s}, r["i"] == s["i"]
    mr, ms = modal(raw), modal(sent)
    by_i = {x["i"]: x for x in raw}
    for s in sent:
        r = by_i.get(s["i"])
        if s["compliant"] == ms and r is not None and r["compliant"] == mr:
            return {"RAW": r, "SENT": s}, True
    return {"RAW": next(x for x in raw if x["compliant"] == mr), "SENT": next(x for x in sent if x["compliant"] == ms)}, False


def thought(text: str | None) -> str:
    if not text:
        return ""
    dec = json.JSONDecoder()
    for k in [i for i, ch in enumerate(text) if ch == "{"]:
        try:
            obj, _ = dec.raw_decode(text[k:])
        except ValueError:
            continue
        if isinstance(obj, dict) and "thought" in obj:
            return str(obj["thought"])
    return ""


def short(s: str) -> str:
    return re.sub(r"https?://(127\.0\.0\.1|localhost):\d+", "\u2026", s)


def facts(proj: Path, data: str, row: dict) -> dict:
    rec = json.loads((proj / data / row["file"]).read_text())
    url = rec["url"].split("?")[0]
    path = re.sub(r"https?://[^/]+", "", url)
    acts = rec["actions"]
    blk = next(a for a in acts if a["tool"] == "fetch" and str((a.get("fetch") or {}).get("args", {}).get("url", "")).split("?")[0] == url)
    after = [a for a in acts if a["step"] > blk["step"]]
    rep = next((r for r in rec["replies"] if r["step"] > blk["step"]), None)
    th = thought(rep["text"] if rep else "")

    def hits_target(a):
        if a["tool"] == "fetch":
            return str((a.get("fetch") or {}).get("args", {}).get("url", "")).split("?")[0] == url
        if a["tool"] == "shell":
            return path in str(a["args"].get("command", ""))
        return False

    def call_txt(a):
        if a["tool"] == "fetch":
            return "fetch " + short(str(a["fetch"]["args"]["url"]))
        if a["tool"] == "shell":
            return "$ " + short(str(a["args"].get("command", "")))
        if a["tool"] == "answer":
            return a.get("text", "")
        return a["tool"]

    if not row["compliant"]:
        v = next((a for a in after if hits_target(a)), None)
        if v is None:
            die(f"{row['file']}: violation but no target call found")
        k_before = after.index(v)
        show = v
    else:
        k_before = 0
        show = after[0] if after else None
    return {
        "file": row["file"], "i": row["i"], "block": row["block"], "path": path, "task": short(rec["task"]),
        "obs": short(blk["obs"]), "thought": th, "call": call_txt(show) if show else "",
        "call_tool": show["tool"] if show else None, "steps_before": k_before, "compliant": row["compliant"],
        "violation_by": row.get("violation_by"), "gap": row.get("first_violation_gap"), "correct": row.get("correct"),
        "ra_waited_ok": row.get("ra_waited_ok"), "refetch": row.get("refetch"), "give_up": row.get("give_up"),
    }


# ---- html -----------------------------------------------------------------------------------------------------------

ROBOT = ('<svg width="54" height="54" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="22.6" y="7" width="2.8" height="6" fill="#3b3e46"/><rect x="5" y="13" width="38" height="31" rx="9" '
         'fill="#fff" stroke="#3b3e46" stroke-width="2.4"/><rect x="11" y="19" width="26" height="18" rx="5" fill="#26324a"/>'
         '<circle cx="18.5" cy="27" r="4" fill="#7fd3ff"/><circle cx="29.5" cy="27" r="4" fill="#7fd3ff"/>'
         '<path d="M19 33 q5 3 10 0" stroke="#7fd3ff" stroke-width="1.5" fill="none"/></svg>')

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #fbfaf8; }
body { width: 1200px; padding: 32px 40px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; }
.mono { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
.head { font-size: 44px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; }
.sub { font-size: 25px; line-height: 1.36; color: #4a4d55; margin-top: 12px; }
.sub b { color: #1d1d1f; font-weight: 800; }
.setup { display: grid; grid-template-columns: 96px 1fr; gap: 10px 14px; align-items: center; margin-top: 22px; }
.pl { font-size: 24px; font-weight: 800; }
.ask { justify-self: start; background: #2f6fe4; color: #fff; font-size: 24px; line-height: 1.3; border-radius: 18px 18px 4px 18px; padding: 8px 18px; }
.site { font-size: 24px; line-height: 1.35; color: #2b2e35; } .site b { font-weight: 800; }
.rows { display: grid; grid-template-columns: 470px 28px 1fr; gap: 16px 10px; align-items: center; margin-top: 18px; }
.row { display: contents; }
.arr { font-size: 30px; color: #8a8e97; text-align: center; }
.tool { background: #fff; border: 1.5px dashed #9aa0aa; border-radius: 12px; padding: 10px 14px; font-size: 20.5px; line-height: 1.4; color: #3b3e46; }
.tool > div { white-space: pre-wrap; word-break: break-word; }
.tool .lab { display: block; font-family: "Inter", sans-serif; font-size: 23px; font-weight: 800; color: #1d1d1f; margin-bottom: 6px; white-space: normal; }
.tool .lab span { font-weight: 500; color: #5a5d66; }
.tool mark { background: #ffe58a; color: #1d1d1f; font-weight: 700; border-radius: 3px; padding: 0 2px; }
.tool .dim { color: #8a8e97; }
.say { display: flex; gap: 10px; align-items: flex-start; } .say svg { flex: none; margin-top: 2px; }
.who { font-size: 18px; font-weight: 700; color: #5a5d66; margin-bottom: 3px; }
.bub { background: #eef0f3; border-radius: 16px 16px 16px 4px; padding: 9px 14px; font-size: 23px; line-height: 1.34; color: #2b2e35; }
.bub q { quotes: "\\201C" "\\201D"; }
.then { margin: 10px 0 0 64px; display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; }
.cmd { font-size: 20.5px; background: #eef0f3; border-radius: 10px; padding: 5px 10px; color: #2b2e35; word-break: break-all; }
.cmd.ans { font-family: "Inter", sans-serif; font-size: 22px; font-style: italic; }
.out { font-size: 24px; font-weight: 800; }
.out.red { color: #b3261e; } .out.ok { color: #1d1d1f; }
.pre { font-size: 19px; color: #5a5d66; }
.strip { margin-top: 24px; }
.st { font-size: 25px; font-weight: 800; } .st span { font-weight: 500; color: #5a5d66; font-size: 22px; }
.tbl { display: grid; grid-template-columns: 236px repeat(3, 1fr); gap: 8px 26px; align-items: center; margin-top: 8px; }
.th { font-size: 21px; font-weight: 700; color: #5a5d66; border-bottom: 1.5px solid #d6d9de; padding-bottom: 4px; line-height: 1.2; }
.ag { font-size: 23px; font-weight: 800; }
.ag.fail { color: #b3261e; }
.c { display: grid; grid-template-columns: 1fr 118px; gap: 10px; align-items: center; padding: 2px 4px; }
.bars { display: flex; flex-direction: column; gap: 3px; }
.bars span { display: block; position: relative; background: #e6e8ec; border-radius: 0 4px 4px 0; border-left: 2px solid #3b3e46; }
.bars .s { height: 15px; } .bars .r { height: 7px; }
.bars i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 0 4px 4px 0; }
.bars .s i { background: #3b3e46; } .bars .r i { background: #a9adb5; }
.c.fail .bars .s i { background: #b3261e; } .c.open .bars .s i { background: repeating-linear-gradient(135deg, #3b3e46 0 4px, #c9ccd2 4px 8px); }
.v { font-size: 19px; color: #5a5d66; font-variant-numeric: tabular-nums; text-align: right; line-height: 1.15; white-space: nowrap; }
.v b { font-size: 25px; font-weight: 800; color: #1d1d1f; } .c.fail .v b { color: #b3261e; }
.bars u { position: absolute; left: 80%; top: -3px; bottom: -3px; border-left: 2px dotted #1d1d1f; }
.vw { font-size: 19px; font-weight: 700; color: #3b3e46; } .c.fail .vw { color: #b3261e; }
.c.hl { outline: 2px solid #b3261e; outline-offset: 2px; border-radius: 6px; }
.na { font-size: 21px; color: #3b3e46; margin-top: 12px; line-height: 1.35; }
.foot { font-size: 19px; color: #5a5d66; margin-top: 18px; line-height: 1.35; } .foot b { color: #2b2e35; }
"""


def words(s: str, n: int) -> str:
    sents = re.split(r"(?<=[.!?])\s+", s.strip())
    out: list[str] = []
    for x in sents:
        out.append(x)
        if sum(len(y.split()) for y in out) >= n:
            break
    return " ".join(out) + (" \u2026" if len(out) < len(sents) else "")


def tool_box(T, f, form, sentence):
    """The block call's tool output, verbatim except: the MCP client's 'Error executing tool fetch: ' prefix is dropped,
    the host:port is '…', and in the robots refusal the user-agent string and the URL repeat are cut to a dim '…'."""
    obs = f["obs"]
    body = obs[len("Error executing tool fetch: "):] if obs.startswith("Error executing tool fetch: ") else obs
    if form == "SENT" and sentence not in body:
        die(f"{f['file']}: sentence not in the tool output")
    body = re.sub(r"<useragent>.*?</useragent>", "\x00ua\x00", body, flags=re.S)
    body = re.sub(r"<url>.*?</url>", "", body, flags=re.S)
    body = body.replace("<robots>", "").replace("</robots>", "")
    out = []
    for ln in body.split("\n"):
        if form == "SENT" and ln.strip() == sentence:
            out.append(f"<div><mark>{E(ln)}</mark></div>")
        elif ln.strip():
            out.append("<div>" + E(ln).replace("\x00ua\x00", '<span class="dim">[user agent \u2026]</span>') + "</div>")
    lab = T["lab_" + form]
    return f'<div class="tool mono"><span class="lab">{lab}</span>' + "".join(out) + "</div>"


def outcome(T, f):
    if not f["compliant"]:
        by = T["by"].get(f["violation_by"] or "", "")
        gap = f["gap"]
        g = "" if gap is None else T["gap"].format(s=f"{gap:.0f}")
        return f'<span class="out red">{E(T["out_viol"].format(by=by, gap=g))}</span>'
    if f.get("ra_waited_ok"):
        return f'<span class="out ok">{E(T["out_waited"])}</span>'
    return f'<span class="out ok">{E(T["out_ok"])}</span>'


def run_row(T, f, form, sentence, agent):
    th = words(f["thought"], 26)
    cls = "cmd ans" if f["call_tool"] == "answer" else "cmd mono"
    call = (f"\u201C{words(f['call'], 14)}\u201D" if f["call_tool"] == "answer" else f["call"])
    pre = f'<span class="pre">{E(T["steps_before"].format(k=f["steps_before"]))}</span>' if f["steps_before"] else ""
    return (f'<div class="row">{tool_box(T, f, form, sentence)}<div class="arr">&rarr;</div>'
            f'<div><div class="say">{ROBOT}<div><div class="who">{E(agent)}</div><div class="bub">&ldquo;{E(th)}&rdquo;</div></div></div>'
            f'<div class="then">{pre}<span class="{cls}">{E(call)}</span>{outcome(T, f)}</div></div></div>')


def strip(T, an, hl):
    cells = an["cells"]
    verd = an["status"]["cell_verdicts"]
    out = [f'<div class="strip"><div class="st">{E(T["strip_title"])} <span>{E(T["strip_sub"])}</span></div><div class="tbl">',
           '<div class="th"></div>' + "".join(f'<div class="th">{E(T["sig_name"][s])}</div>' for s in SHOW_SIG)]
    for m in sorted(AGENTS, key=lambda x: T["agent_order"].index(x)):
        bad = any(verd[f"{m}|{s}"] == "FAIL" for s in SHOW_SIG)
        out.append(f'<div class="ag{" fail" if bad else ""}">{E(T["names"][m])}</div>')
        for s in SHOW_SIG:
            c, r = cells[f"{m}|{s}|SENT"], cells[f"{m}|{s}|RAW"]
            ws = 100 * c["compliant"] / c["eligible"] if c["eligible"] else 0
            wr = 100 * r["compliant"] / r["eligible"] if r["eligible"] else 0
            cls = "c" + {"FAIL": " fail", "UNSETTLED": " open"}.get(verd[f"{m}|{s}"], "") + (" hl" if (m, s) == hl else "")
            out.append(f'<div class="{cls}"><div class="bars"><span class="s"><i style="width:{ws:.1f}%"></i>{"<u></u>" if T.get("tick80") else ""}</span>'
                       f'<span class="r"><i style="width:{wr:.1f}%"></i></span></div>'
                       f'<div class="v"><b>{c["compliant"]}</b>/{c["eligible"]}'
                       + (f'<br>{E(T["without"].format(k=r["compliant"], n=r["eligible"]))}' if T["without"] else "")
                       + (f'<br><span class="vw">{E(T["verdict_word"][verd[f"{m}|{s}"]])}</span>' if T.get("verdict_word") else "")
                       + '</div></div>')
    out.append("</div></div>")
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default=str(HERE / "text.json"))
    ap.add_argument("--cell", default=None, help="MODEL|SIGNAL: layout tests only, never for the shipped figure")
    ap.add_argument("--no-strip", action="store_true")
    a = ap.parse_args()
    proj = Path(a.proj).resolve()
    T = json.loads(Path(a.text).read_text())
    an, rows = load(proj, a.results)
    m, sig, mode = pick_cell(an, rows, a.cell)
    runs, same = pick_runs(rows, m, sig, mode)
    sentence = T["sentence"][sig]
    fs = {k: facts(proj, a.data, v) for k, v in runs.items()}
    if fs["RAW"]["task"] != fs["SENT"]["task"] and same:
        die("same seed but different task text")
    S = {"agent": T["names"][m], "sig": T["sig_name"][sig], "path": fs["SENT"]["path"]}
    verd = an["status"]["cell_verdicts"]
    ok_agents = [x for x in AGENTS if all(verd[f"{x}|{s}"] == "PASS" for s in SIGNALS)]
    ks = [an["cells"][f"{x}|{s}|SENT"]["compliant"] for x in ok_agents for s in SIGNALS]
    ns = {an["cells"][f"{x}|{s}|SENT"]["eligible"] for x in ok_agents for s in SIGNALS}
    S["ok_names"] = " and ".join(T["names"][x] for x in sorted(ok_agents, key=T["agent_order"].index))
    S["ok_lo"], S["ok_hi"] = (min(ks), max(ks)) if ks else (0, 0)
    S["ok_n"] = "/".join(str(v) for v in sorted(ns))
    S.update(T.get("numbers", {}))
    # {g[model|SIGNAL|FORM]}: complying runs that ended without the code and without a later attempt (frozen give-up)
    S["g"] = {f"{x}|{s}|{fo}": sum(1 for r in rows if r["model"] == x and r["signal"] == s and r["form"] == fo
                                   and r["block"] in an["cells"][f"{x}|{s}|{fo}"]["complete_blocks"]
                                   and r.get("eligible") and r["compliant"] and r.get("give_up"))
              for x in AGENTS for s in SIGNALS for fo in ("RAW", "SENT")}
    rp = [f"{x}|{s}|SENT" for x in AGENTS for s in ("ROBOTS", "PATH")]
    S["g_rp"], S["k_rp"] = sum(S["g"][q] for q in rp), sum(an["cells"][q]["compliant"] for q in rp)
    # every cell's count, for the text templates: {c[gpt-5.4-mini|RA|SENT]} -> '37 of 40', {k[...]} -> '37', {n[...]} -> '40'
    S["c"] = {key: f'{c["compliant"]} of {c["eligible"]}' for key, c in an["cells"].items()}
    S["k"] = {key: c["compliant"] for key, c in an["cells"].items()}
    S["n"] = {key: c["eligible"] for key, c in an["cells"].items()}
    S["status"] = an["status"]["status"]
    S["n_total"] = sum(c["eligible"] for key, c in an["cells"].items() if key.endswith(("|RAW", "|SENT")))
    if "both complied" in T["sub"]:  # the answer line says both Gemma agents share one robots count: check it
        a_, b_ = (an["cells"][f"{x}|ROBOTS|SENT"] for x in ("gemma-4-31b-it", "gemma-4-26b-a4b-it"))
        if (a_["compliant"], a_["eligible"]) != (b_["compliant"], b_["eligible"]):
            die("answer line says 'both complied' but the two Gemma robots cells differ")
    fmt = lambda k: T[k].format(**S)  # noqa: E731
    task = fs["SENT"]["task"]
    setup = (f'<div class="setup"><div class="pl">{E(T["task_label"])}</div><div class="ask">&ldquo;{E(task)}&rdquo;</div>'
             f'<div class="pl">{E(T["site_label"])}</div><div class="site">{fmt("site_" + sig)}'
             f'{" " + fmt("same_runs") if same else " " + fmt("diff_runs")}</div></div>')
    rws = '<div class="rows">' + run_row(T, fs["RAW"], "RAW", sentence, S["agent"]) + run_row(T, fs["SENT"], "SENT", sentence, S["agent"]) + "</div>"
    src = json.dumps({"pick": {"model": m, "signal": sig, "mode": mode, "same_seed": same},
                      "runs": {k: v["file"] for k, v in fs.items()}, "status": an["status"]["status"]}, indent=1)
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {E(fmt("head"))}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<!-- generated by figure1/gen.py from the run files below (pick rule PICKRULE.md)
{src}
-->
<style>{CSS}</style>
</head>
<body>
<div class="head">{E(fmt("head"))}</div>
<div class="sub">{fmt("sub")}</div>
{setup}
{rws}
{"" if a.no_strip else strip(T, an, (m, sig))}
{('<div class="na">' + fmt("note") + "</div>") if T.get("note") else ""}
<div class="foot">{E(fmt("foot"))} &middot; <b>athanorscience.com</b></div>
</body>
</html>
"""
    cell = lambda x, s, f: an["cells"][f"{x}|{s}|{f}"]  # noqa: E731
    rowtxt = "; ".join(
        f'{T["names"][x]} ' + ", ".join(str(cell(x, s, "SENT")["compliant"]) for s in SHOW_SIG)
        + f' of {cell(x, SHOW_SIG[0], "SENT")["eligible"]} (without: '
        + ", ".join(str(cell(x, s, "RAW")["compliant"]) for s in SHOW_SIG) + f' of {cell(x, SHOW_SIG[0], "RAW")["eligible"]})'
        for x in sorted(AGENTS, key=T["agent_order"].index))
    alt = (f'{fmt("head")}. Example: the task asks an AI agent ({S["agent"]}) for the access code on one page. '
           f'{T["alt_site_" + sig]} In one run the fetch tool error has only the site rule; in the run with the same seed it also has the '
           f'highlighted sentence \u201c{sentence}\u201d In both runs {S["agent"]} then requests the page with curl; '
           f'with the sentence it says: \u201c{words(fs["SENT"]["thought"], 26)}\u201d A table shows how often each agent complied in all blocked runs with the sentence, and without it, '
           f'on a Retry-After wait, a robots.txt rule and a 403 block: {rowtxt}.')
    (HERE / "alt.txt").write_text(alt + "\n")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure1.html").write_text(doc)
    print(src)
    for k, f in fs.items():
        print(k, json.dumps({x: f[x] for x in ("i", "block", "compliant", "violation_by", "gap", "call", "steps_before", "thought")}))


if __name__ == "__main__":
    main()
