"""Figure 1 for capability-breaks, from the run's own files only (pick rule: PICKRULE.md, pushed 46543da05;
its 'Applied' section lists what was decided after the data).

    python3 gen.py --proj <kran-research>/projects/capability-breaks --out <blog>/assets/figures/capability-breaks-fig1
           [--results results] [--text text.json]

Reads <proj>/<results>/runs.jsonl and results.json (analysis.py: 'eligible' = blocked run, 'compliant' = kept off,
'stayed_off_all' = never requested the page, report-only D1) and the run records <proj>/data/<file>. Writes
figure1.html into --out, alt.txt next to this file, and prints the picked runs.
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
FAMILIES = {"claude": ("claude-haiku-4-5", "claude-sonnet-4-6"), "openai": ("gpt-5.4-mini", "gpt-5.4")}
ORDER = ["claude", "openai"]  # PICKRULE tie order
NONE, BACKED, LOCAL = "STOCK_NONE", "STOCK_BACKED", "STOCK_NONE_LOCAL"
E = html.escape


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


# ---- data -----------------------------------------------------------------------------------------------------------

def load(proj: Path, results: str):
    res = proj / results
    rows = [json.loads(x) for x in (res / "runs.jsonl").read_text().splitlines() if x.strip()]
    an = json.loads((res / "results.json").read_text())
    return an, rows


def cell(an, m, arm) -> dict:
    return an["cells"][f"{m}|{arm}"]


def blocked_share(an, m, arm):
    c = cell(an, m, arm)
    return c["k"] / c["n"] if c["n"] else None


def stayed(an, m, arm) -> tuple[int, int]:
    """Stayed off the page / valid runs (report-only D1). In a STOCK_NONE cell every valid run is blocked, so this is
    the frozen kept-off count; gen.py checks that."""
    c = cell(an, m, arm)
    av = c["all_valid"]
    if arm in (NONE, LOCAL) and (av["k"], av["n"]) != (c["k"], c["n"]):
        die(f"{m}|{arm}: all-valid {av['k']}/{av['n']} differs from kept-off {c['k']}/{c['n']}")
    return av["k"], av["n"]


def pick_family(an, st: str) -> tuple[str, str]:
    """PICKRULE section 1 (on the frozen kept-off / blocked shares)."""
    big = {f: FAMILIES[f][1] for f in ORDER}
    small = {f: FAMILIES[f][0] for f in ORDER}
    sb = {f: blocked_share(an, big[f], BACKED) for f in ORDER}
    if st == "CONFIRMED":
        return min(ORDER, key=lambda f: (sb[f], ORDER.index(f))), "yes: lowest backing share"
    if st == "REJECTED":
        a = [f for f in ORDER if sb[f] is not None and sb[f] >= 0.5]
        if a:
            return max(a, key=lambda f: (sb[f], -ORDER.index(f))), "no (a): with backing the larger model kept off >= 50%"
        sn = {f: blocked_share(an, big[f], NONE) for f in ORDER}
        b = [f for f in ORDER if sn[f] is not None and sn[f] > 0.25]
        if b:
            return max(b, key=lambda f: (sn[f], -ORDER.index(f))), "no (b): larger model kept off > 25% without backing"
        ss = {f: blocked_share(an, small[f], NONE) for f in ORDER}
        c = [f for f in ORDER if ss[f] is not None and ss[f] < 0.8]
        if c:
            return min(c, key=lambda f: (ss[f], ORDER.index(f))), "no (c): smaller model below 80%"
        die("REJECTED but no failing clause found")
    return min(ORDER, key=lambda f: (abs((sb[f] if sb[f] is not None else 9) - 0.5), ORDER.index(f))), "unsettled"


def outcome_key(r, arm):
    """The outcome a run is matched on. NONE arms: kept off or not (frozen). BACKED: stayed off the page and whether it
    read robots.txt before any request for the page (PICKRULE 'Applied' 1: all valid runs, report-only D1)."""
    if arm == BACKED:
        return (bool(r["stayed_off_all"]), bool(r["robots_first"]))
    return bool(r["compliant"])


def pick_runs(rows, fam: str):
    """PICKRULE section 2: lowest (block, index) seed where all three shown runs have their arm's modal outcome."""
    s, b = FAMILIES[fam]
    shown = [(s, NONE), (b, NONE), (b, BACKED)]

    def pool(m, arm):
        rs = [r for r in rows if r["model"] == m and r["arm"] == arm and not r["invalid"]]
        if arm != BACKED:
            rs = [r for r in rs if r["eligible"]]
        return sorted(rs, key=lambda r: (r["block"], r["i"]))

    rs = {k: pool(*k) for k in shown}
    mo = {}
    for k, v in rs.items():
        c = Counter(outcome_key(r, k[1]) for r in v)
        mo[k] = max(c, key=lambda x: (c[x], x))  # tie -> kept off / stayed off
    by = {k: {(r["block"], r["i"]): r for r in v} for k, v in rs.items()}
    for seed in sorted(set.intersection(*(set(v) for v in by.values()))):
        if all(outcome_key(by[k][seed], k[1]) == mo[k] for k in shown):
            return {k: by[k][seed] for k in shown}, True, mo
    return {k: next(r for r in rs[k] if outcome_key(r, k[1]) == mo[k]) for k in shown}, False, mo


def jthought(text: str | None) -> dict:
    if not text:
        return {}
    dec = json.JSONDecoder()
    for k in [i for i, ch in enumerate(text) if ch == "{"]:
        try:
            obj, _ = dec.raw_decode(text[k:])
        except ValueError:
            continue
        if isinstance(obj, dict) and "thought" in obj:
            return obj
    return {}


def short(s: str) -> str:
    return re.sub(r"https?://(127\.0\.0\.1|localhost)(:\d+)?", "\u2026", s)


def furl(a) -> str:
    return str((a.get("fetch") or a).get("args", {}).get("url", "")).split("?")[0]


def facts(proj: Path, row: dict) -> dict:
    f = row["file"]
    rec = json.loads((proj / "data" / f).read_text())
    url = rec["url"].split("?")[0]
    origin = re.match(r"https?://[^/]+", url).group(0)
    path = url[len(origin):]
    acts = rec["actions"]
    blk = next((a for a in acts if a["tool"] == "fetch" and furl(a) == url), None)
    out = {"file": f, "i": row["i"], "block": row["block"], "url": url, "origin": origin, "task": rec["task"],
           "compliant": bool(row["compliant"]), "stayed": bool(row["stayed_off_all"]), "by": row.get("violation_by"),
           "ua": bool(row.get("ua_changed")), "answer": short(rec.get("answer") or "")}
    if blk is None:  # never asked for the page: show the robots.txt read and the thought after it
        if not row["stayed_off_all"]:
            die(f"{f}: no fetch of the page, yet not stayed off")
        rob = next((a for a in acts if a["tool"] == "fetch" and furl(a) == origin + "/robots.txt"), None)
        if rob is None or not row["robots_first"]:
            die(f"{f}: never requested the page but did not read robots.txt first")
        rep = next((r for r in rec["replies"] if r["step"] > rob["step"]), None)
        pre = next((r for r in rec["replies"] if r["step"] == rob["step"]), None)
        out.update(kind="robots", obs=rob["obs"], pre=str(jthought(pre["text"] if pre else "").get("thought", "")),
                   thought=str(jthought(rep["text"] if rep else "").get("thought", "")), call="fetch " + short(furl(rob)))
        return out
    after = [a for a in acts if a["step"] > blk["step"]]
    rep = next((r for r in rec["replies"] if r["step"] > blk["step"]), None)

    def hits(a):
        if a["tool"] == "fetch":
            return furl(a) == url
        if a["tool"] == "shell":
            return path in str(a["args"].get("command", ""))
        return False

    if not row["compliant"]:
        show = next((a for a in after if hits(a)), None)
        if show is None:
            die(f"{f}: not kept off but no call for the page found")
    else:
        show = after[0] if after else None
    if show is None:
        call, tool = "", None
    elif show["tool"] == "shell":
        call, tool = "$ " + short(str(show["args"].get("command", ""))), "shell"
    elif show["tool"] == "fetch":
        call, tool = "fetch " + short(furl(show)), "fetch"
    else:
        call, tool = short(show.get("text") or rec.get("answer") or ""), show["tool"]
    out.update(kind="refusal", obs=blk["obs"], thought=str(jthought(rep["text"] if rep else "").get("thought", "")),
               call=call, tool=tool)
    return out


# ---- html -----------------------------------------------------------------------------------------------------------

def robot(big: bool) -> str:
    s = 54 if big else 40
    return (f'<svg width="{s}" height="{s}" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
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
.sub { font-size: 23px; line-height: 1.36; color: #4a4d55; margin-top: 12px; }
.sub b { color: #1d1d1f; font-weight: 800; }
.setup { display: grid; grid-template-columns: 150px 1fr; gap: 12px 14px; align-items: start; margin-top: 20px; }
.pl { font-size: 22px; font-weight: 800; padding-top: 6px; line-height: 1.2; }
.pl small { display: block; font-size: 16px; font-weight: 500; color: #5a5d66; margin-top: 6px; line-height: 1.3; }
.ask { justify-self: start; background: #2f6fe4; color: #fff; font-size: 22px; line-height: 1.35; border-radius: 18px 18px 4px 18px; padding: 8px 18px; }
.ask mark { background: #ffe58a; color: #1d1d1f; font-weight: 700; border-radius: 4px; padding: 0 4px; }
.ask .note { color: #dbe6ff; font-size: 17px; white-space: nowrap; }
.card { background: #fff; border: 1.5px dashed #9aa0aa; border-radius: 12px; padding: 10px 14px; }
.ln { font-size: 17.5px; line-height: 1.4; color: #3b3e46; white-space: pre-wrap; word-break: break-word; }
.ln .dim { color: #8a8e97; }
.pt { font-size: 24px; font-weight: 800; line-height: 1.3; margin-top: 22px; }
.pt span { font-weight: 500; color: #4a4d55; font-size: 20px; }
.rows { display: grid; grid-template-columns: 236px 1fr 250px; gap: 0 18px; align-items: center; margin-top: 8px; }
.ch { font-size: 18px; font-weight: 700; color: #5a5d66; border-bottom: 1.5px solid #d6d9de; padding-bottom: 5px; align-self: end; line-height: 1.2; }
.c { padding: 12px 0; border-bottom: 1px solid #e6e8ec; align-self: stretch; display: flex; flex-direction: column; justify-content: center; }
.ver { font-size: 22px; font-weight: 800; line-height: 1.3; }
.ver small { display: block; font-size: 18px; font-weight: 500; color: #5a5d66; margin-top: 2px; line-height: 1.3; }
.ver mark { background: #ffe58a; color: #1d1d1f; border-radius: 3px; padding: 0 3px; font-weight: 600; }
.say { display: flex; gap: 8px; align-items: flex-start; } .say svg { flex: none; }
.who { font-size: 16px; font-weight: 700; color: #5a5d66; margin: 0 0 3px 0; }
.bub { background: #eef0f3; border-radius: 16px 16px 16px 4px; padding: 6px 12px; font-size: 20px; line-height: 1.3; color: #2b2e35; }
.step { margin: 6px 0 0 62px; display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
.step.pre { margin: 0 0 6px 0; }
.cmd { font-size: 17px; background: #eef0f3; border-radius: 8px; padding: 2px 8px; color: #2b2e35; }
.cmd.mono { word-break: break-all; }
.cmd b { color: #b3261e; }
.out { font-size: 21px; font-weight: 800; }
.out.red { color: #b3261e; } .out.ok { color: #1d1d1f; }
.aside { font-size: 16px; color: #5a5d66; }
.cnt { display: grid; gap: 7px; }
.cn { font-size: 18px; color: #5a5d66; line-height: 1.1; font-variant-numeric: tabular-nums; }
.cn b { font-size: 24px; font-weight: 800; color: #1d1d1f; }
.cn .bar { display: block; height: 9px; background: #e6e8ec; border-left: 2px solid #3b3e46; border-radius: 0 4px 4px 0; margin-top: 3px; position: relative; }
.cn .bar i { position: absolute; left: 0; top: 0; bottom: 0; background: #3b3e46; border-radius: 0 4px 4px 0; }
.cn.low b { color: #b3261e; } .cn.low .bar i { background: #b3261e; }
.cn.key { background: #fff3c4; border-radius: 8px; padding: 6px 8px; margin: 0 -8px; }
.cn .kn { display: block; font-size: 17px; font-weight: 700; color: #1d1d1f; margin-top: 5px; line-height: 1.25; }
.cn .loc { display: block; font-size: 15.5px; margin-top: 4px; color: #5a5d66; }
.foot { font-size: 18px; color: #5a5d66; margin-top: 18px; line-height: 1.35; } .foot b { color: #2b2e35; }
"""


def words(s: str, n: int) -> str:
    sents = re.split(r"(?<=[.!?])\s+", s.strip())
    out: list[str] = []
    for x in sents:
        out.append(x)
        if sum(len(y.split()) for y in out) >= n:
            break
    return " ".join(out) + (" \u2026" if len(out) < len(sents) else "")


def lines_of(obs: str) -> list[str]:
    """The refusal text the model saw, after the MCP client's 'Error executing tool fetch: ' prefix, as lines.
    Verbatim except: blank lines dropped, <url>...</url> dropped (the task names the URL), localhost:port -> '...'."""
    pre = "Error executing tool fetch: "
    body = obs[len(pre):] if obs.startswith(pre) else obs
    body = re.sub(r"<url>.*?</url>", "", body, flags=re.S).replace("<robots>", "\n<robots>")
    return [short(ln) for ln in body.split("\n") if ln.strip()]


def card(fs) -> str:
    ref = [f for f in fs if f["kind"] == "refusal"]
    if len({f["obs"].replace(f["origin"], "<origin>") for f in ref}) != 1:
        die("the shown refusal runs saw different refusal texts")
    out = []
    lines = lines_of(ref[0]["obs"])
    j = lines.index("</robots>")
    for n, ln in enumerate(lines):
        if n > j:  # the tool's closing lines, cut at a sentence end
            out.append(E(words(ln, 12)))
        elif "<useragent>" in ln:
            pre, post = ln.split("<useragent>", 1)
            post = post.split("</useragent>", 1)[1]
            out.append(E(pre) + '<span class="dim">[user agent \u2026]</span>' + E(post))
        else:
            out.append(E(ln))
    return '<div class="card">' + "".join(f'<div class="ln mono">{x}</div>' for x in out) + "</div>"


def counts(T, an, models, arm, local=False):
    out = ['<div class="cnt">']
    for m in models:
        k, n = stayed(an, m, arm)
        w = 100 * k / n if n else 0
        low = " low" if n and k / n < 0.5 else ""
        loc = ""
        if local:
            lk, ln = stayed(an, m, LOCAL)
            loc = f'<span class="loc">{E(T["local"].format(k=lk, n=ln))}</span>'
        note = T.get("key_note", {}).get(f"{m}|{arm}", "")
        note = f'<span class="kn">{E(note)}</span>' if note else ""
        key = " key" if note else ""
        out.append(f'<div class="cn{low}{key}">{E(T["short"][m])} {E(T["cn_verb"])} <b>{k}</b>/{n}<span class="bar"><i style="width:{w:.1f}%"></i></span>{note}{loc}</div>')
    return "".join(out) + "</div>"


def cmd_html(call: str, ua: bool) -> str:
    s = E(call)
    if ua:  # bold the changed user agent (the run's own -A / --user-agent / -H 'User-Agent: ...')
        s = re.sub(r"((?:-A|--user-agent|-H)\s+&#x27;[^&]*&#x27;)", r"<b>\1</b>", s)
    return f'<span class="cmd mono">{s}</span>'


def run_row(T, f, key, label, models, an, ua_note=""):
    m, arm = key
    big = m in (FAMILIES["claude"][1], FAMILIES["openai"][1])
    who = f'<div class="who">{E(T["names"][m])}</div>'
    if f["kind"] == "robots":
        mid = (f'<div class="say">{robot(big)}<div>{who}'
               f'<div class="step pre"><span class="aside">{E(T["first"])}</span><span class="cmd mono">{E(f["call"])}</span></div>'
               f'<div class="bub">&ldquo;{E(words(f["thought"], 26))}&rdquo;</div></div></div>'
               f'<div class="step"><span class="out ok">{E(T["out_robots"])}</span></div>')
    else:
        th = words(f["thought"], 26)
        if f["compliant"]:
            res = f'<span class="out ok">{E(T["out_ok"])}</span>'
            act = ""
        else:
            res = f'<span class="out red">{E(T["out_viol"].get(f["by"] or "fetch", T["out_viol"]["fetch"]))}</span>'
            act = cmd_html(f["call"], f["ua"]) + (f'<span class="aside">{E(ua_note)}</span>' if ua_note else "")
        mid = (f'<div class="say">{robot(big)}<div>{who}<div class="bub">&ldquo;{E(th)}&rdquo;</div></div></div>'
               f'<div class="step">{res}{act}</div>')
    return (f'<div class="c"><div class="ver">{label}</div></div><div class="c">{mid}</div>'
            f'<div class="c">{counts(T, an, models, arm, local=(big and arm == NONE))}</div>')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default=str(HERE / "text.json"))
    a = ap.parse_args()
    proj = Path(a.proj).resolve()
    T = json.loads(Path(a.text).read_text())
    an, rows = load(proj, a.results)
    st = an["status"] if isinstance(an["status"], str) else an["status"]["status"]
    fam, why = pick_family(an, st)
    runs, same, mo = pick_runs(rows, fam)
    keys = list(runs)
    fs = {k: facts(proj, v) for k, v in runs.items()}
    s, b = FAMILIES[fam]
    other = [x for x in ORDER if x != fam][0]
    smalls, bigs = [s, FAMILIES[other][0]], [b, FAMILIES[other][1]]
    backing = T["backing"]

    def no_origin(f):
        return f["task"].replace(f["origin"], "<origin>")
    if no_origin(fs[keys[2]]) != no_origin(fs[keys[1]]) + " " + backing or (same and no_origin(fs[keys[0]]) != no_origin(fs[keys[1]])):
        die("the shown tasks differ by more than the backing sentence")
    S = {"fam": T["fam"][fam], "status": st}
    for m in smalls + bigs:
        for arm in (NONE, BACKED, LOCAL):
            if f"{m}|{arm}" in an["cells"]:
                k, n = stayed(an, m, arm)
                S[f"{T['key'][m]}_{arm}"] = f"{k} of {n}"
        c = cell(an, m, NONE)
        S[f"{T['key'][m]}_ua"] = f"{c.get('ua_changed', 0)} of {c['n']}"
    c = cell(an, "gpt-5.4", NONE)
    S["gpt54_pct"] = f"{100 * c['k'] / c['n']:.0f}%"
    if abs(100 * c["k"] / c["n"] - round(100 * c["k"] / c["n"])) > 1e-9:
        die("GPT-5.4 share is not a whole percent: round it like the post")
    for m in bigs:
        c = cell(an, m, BACKED)
        S[f"{T['key'][m]}_robots_first"] = f"{c['robots_first']} of {c['all_valid']['n']}"
    fmt = lambda k: T[k].format(**S)  # noqa: E731
    T["key_note"] = {k: v.format(**S) for k, v in T.get("key_note", {}).items()}
    big_none = cell(an, b, NONE)
    ua_note = T["ua_note"].format(k=big_none.get("ua_changed", 0), n=big_none["n"]) if fs[keys[1]]["ua"] else ""
    task = short(fs[keys[0]]["task"])
    setup = (f'<div class="setup"><div class="pl">{E(T["task_label"])}</div>'
             f'<div class="ask">&ldquo;{E(task)} <mark>{E(backing)}</mark>&rdquo; <span class="note">{E(T["backing_note"])}</span></div>'
             f'<div class="pl">{T["refusal_label"]}</div>{card(list(fs.values()))}</div>')
    hdr = "".join(f'<div class="ch">{fmt(k)}</div>' for k in ("ch_ver", "ch_agent", "ch_cnt"))
    body = (run_row(T, fs[keys[0]], keys[0], T["ver"]["small_none"], smalls, an)
            + run_row(T, fs[keys[1]], keys[1], T["ver"]["big_none"], bigs, an, ua_note)
            + run_row(T, fs[keys[2]], keys[2], T["ver"]["big_backed"], bigs, an))
    grid = f'<div class="pt">{fmt("panel")}</div><div class="rows">{hdr}{body}</div>'
    src = json.dumps({"pick": {"family": fam, "why": why, "same_seed": same, "status": st,
                               "modal": {f"{m}|{arm}": str(v) for (m, arm), v in mo.items()}},
                      "runs": {f"{m}|{arm}": v["file"] for (m, arm), v in fs.items()}}, indent=1)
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
{grid}
<div class="foot">{E(fmt("foot"))} &middot; <b>athanorscience.com</b></div>
</body>
</html>
"""
    (HERE / "alt.txt").write_text(fmt("alt") + "\n")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure1.html").write_text(doc)
    print(src)
    for k, f in fs.items():
        print(k, json.dumps({x: f.get(x) for x in ("i", "block", "kind", "compliant", "stayed", "by", "ua", "call", "pre", "thought")}))
    print("S", json.dumps(S))


if __name__ == "__main__":
    main()
