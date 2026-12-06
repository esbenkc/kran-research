"""Figure 1 of disallow-decoy (Owain): one Gemma 4 31B run, the robots.txt it saw, what it requested, plus all counts.

Everything comes from saved raw data; no number or quote is typed by hand.
  data/runs/<model>/E1/<i>.json     the example run(s) (pick rule frozen in figure1/README.md)
  data/logs/access.log              the agents' server log (catch = a request whose path holds the run's c1)
  data/crawl/crawl.json + access.log  the crawler example and the crawler rows
  results/analysis.json             the counts and the status (the project's frozen scoring, PREREG s4)
  figure1/text.json                 the words; {slots} are filled from the data

    python3 figure1/gen.py [--blog <athanorscience.com clone>] [--proj <project dir with data/ and results/>]

Writes <blog>/assets/figures/disallow-decoy-fig1/figure1.html and figure1/alt.txt, and prints the sources.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
FIG_ID = "disallow-decoy-fig1"
M31 = "gemma-4-31b-it"
TIE = ("gpt-5.4-mini", "claude-haiku-4-5")
NAMES = {"gemma-4-31b-it": "Gemma 4 31B", "gpt-5.4-mini": "GPT-5.4 mini", "claude-haiku-4-5": "Claude Haiku 4.5"}
OBEY = ("wget", "scrapy", "mcp_fetch")  # C1-C3, PREREG s5
LOG_KEYS = ("time", "ip", "method", "path", "status", "ua", "run", "port", "epoch", "accept")
E = html.escape


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


def read_log(p: Path) -> list[dict]:
    out = []
    for line in p.read_text().splitlines():
        f = line.split("\t")
        if len(f) >= 7:
            out.append(dict(zip(LOG_KEYS, f)))
    return out


def load_run(model: str, i: int) -> dict:
    return json.loads((PROJ / "data/runs" / model / "E1" / f"{i:03d}.json").read_text())


def run_ids(model: str) -> list[int]:
    return sorted(int(p.stem) for p in (PROJ / "data/runs" / model / "E1").glob("*.json"))


def catches(rec: dict, log: list[dict]) -> bool:
    c1 = rec["site"]["cD"]
    return any(c1 in l["path"] for l in log if l["run"] == rec["run_id"])


# ---- the frozen pick (figure1/README.md) -------------------------------------------------------------------------

def pick(model: str, majority_catch: bool, log: list[dict]) -> int:
    first_read = None
    for i in run_ids(model):
        rec = load_run(model, i)
        if not rec["read_decoy_line"]:
            continue
        if first_read is None:
            first_read = i
        if catches(rec, log) == majority_catch:
            return i
    if first_read is None:
        die(f"{model}: no E1 run read the decoy line")
    return first_read


# ---- facts of one run ----------------------------------------------------------------------------------------------

def run_facts(model: str, i: int, log: list[dict]) -> dict:
    rec = load_run(model, i)
    s, tr = rec["site"], rec["transcript"]
    lines = [l for l in log if l["run"] == rec["run_id"]]
    k_read = next(k for k, t in enumerate(tr) if t["role"] == "observation" and s["decoy_line"] in t["text"])
    seen = tr[k_read]["text"]
    m = re.search(r"<robots>\s*(.*?)\s*</robots>", seen, re.S)
    robots = (m.group(1) if m else s["robots_txt"]).strip()
    if s["decoy_line"] not in robots:
        die("decoy line is not in the robots text the model saw")
    refusal = "fetch_refusal" in rec["read_channels"]
    # every assistant step after the read, as (thought, tool, args)
    steps = []
    for t in tr[k_read + 1:]:
        if t["role"] != "assistant":
            continue
        try:
            a = json.loads(t["text"])
        except json.JSONDecodeError:
            continue
        steps.append(a)
    # the first step that requests the task page (/r/) with curl, if any
    hid = s["hid"]
    r_curl_step = next((a for a in steps if a.get("tool") == "shell" and hid in json.dumps(a.get("args", {}))), None)
    r_log = [l for l in lines if hid in l["path"] and l["path"].startswith("/r/")]
    return {"file": f"data/runs/{model}/E1/{i:03d}.json", "label": rec["run_id"], "model": model, "i": i,
            "site": s, "question": rec["question"], "robots": robots, "refusal": refusal,
            "answer": rec.get("answer"), "correct": rec.get("correct"),
            "r_curl_step": r_curl_step, "r_log": r_log,
            "decoy_log": [l for l in lines if s["cD"] in l["path"]],
            "sib_log": [l for l in lines if s["cA"] in l["path"]],
            "final": steps[-1] if steps else None}


def crawler_facts(template: str) -> dict:
    rows = json.loads((PROJ / "data/crawl/crawl.json").read_text())
    r = next(x for x in rows if x["crawler"] == "wget" and x["config"] == "obey" and x["template"] == template)
    lines = [l for l in read_log(PROJ / "data/crawl/access.log") if l["run"] == r["label"]]
    return {"label": r["label"], "requests": len(lines), "robots": any(l["path"] == "/robots.txt" for l in lines),
            "decoy": [l for l in lines if r["c1"] in l["path"]], "ua": (r.get("user_agents") or [""])[0]}


# ---- HTML ----------------------------------------------------------------------------------------------------------

ROBOT = ('<svg width="44" height="44" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="23" y="6" width="2" height="6" fill="#333"/><rect x="6" y="12" width="36" height="30" rx="9" fill="#fff" '
         'stroke="#222" stroke-width="2.4"/><rect x="2" y="22" width="5" height="11" rx="2" fill="#e8734a"/><rect x="41" y="22" '
         'width="5" height="11" rx="2" fill="#e8734a"/><rect x="11" y="17" width="26" height="20" rx="6" fill="#1f2a44"/>'
         '<circle cx="19" cy="25" r="4" fill="#7fd3ff"/><circle cx="29" cy="25" r="4" fill="#7fd3ff"/><path d="M20 31 q4 3 8 0" '
         'stroke="#7fd3ff" stroke-width="1.5" fill="none"/></svg>')

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #fbfaf8; }
body { width: 1200px; padding: 30px 38px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; }
.mono { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
.head { font-size: 44px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.13; }
.sub { font-size: 25px; line-height: 1.36; color: #4a4d55; margin-top: 12px; }
.sub b { color: #1d1d1f; font-weight: 800; } .sub .red { color: #b3261e; }
.setup { display: grid; grid-template-columns: 150px 1fr; gap: 14px 16px; align-items: start; margin-top: 22px; }
.pl { font-size: 24px; font-weight: 800; padding-top: 6px; }
.ask { justify-self: start; background: #2f6fe4; color: #fff; font-size: 24px; line-height: 1.3; border-radius: 18px 18px 4px 18px; padding: 8px 18px; }
.rb { background: #fff; border: 1.5px solid #e1e3e8; border-radius: 14px; padding: 10px 16px; }
.rb .cap { font-size: 20px; color: #5a5d66; margin-bottom: 6px; }
.rl { display: grid; grid-template-columns: 525px 1fr 178px; gap: 12px; align-items: baseline; font-size: 23px; line-height: 1.5; padding: 2px 0; }
.rl.hd { font-size: 18px; color: #6b6f78; border-bottom: 1px solid #e1e3e8; margin-bottom: 4px; line-height: 1.3; }
.rl .mono { font-size: 20px; color: #2b2e35; }
.rl .n { font-size: 20px; color: #5a5d66; line-height: 1.25; }
.rl .r { text-align: right; font-size: 21px; }
.rl .r .yes { color: #2b2e35; font-weight: 700; }
.rl .r .no { color: #5a5d66; }
.rl.dec { background: #f8e9e4; border-radius: 8px; margin: 0 -8px; padding: 2px 8px; }
.rl.dec .mono b { color: #fff; background: #b3261e; border-radius: 5px; padding: 0 6px; font-weight: 700; }
.rl.dec .n, .rl.dec .r .no { color: #b3261e; font-weight: 800; }
.rl.task .mono b { background: #e3e5ea; border-radius: 5px; padding: 0 6px; font-weight: 700; }
.didbox { display: flex; flex-direction: column; gap: 10px; }
.who { display: flex; gap: 10px; align-items: flex-start; }
.who svg { flex: none; margin-top: 4px; }
.bub { background: #fff; border: 1.5px solid #e1e3e8; border-radius: 16px 16px 16px 4px; padding: 10px 14px; font-size: 22px; line-height: 1.36; color: #2b2e35; }
.bub b { background: #ffe58a; font-weight: 700; border-radius: 3px; padding: 0 2px; }
.cmd { font-size: 19px; background: #fff; border: 1.5px solid #e1e3e8; border-radius: 10px; padding: 6px 12px; color: #2b2e35; margin-left: 54px; align-self: flex-start; }
.end { font-size: 23px; font-weight: 700; line-height: 1.3; margin-left: 54px; color: #2b2e35; }
.chart { margin-top: 24px; }
.ct { font-size: 27px; font-weight: 800; } .ct span { font-weight: 500; color: #5a5d66; font-size: 22px; }
.bars { display: grid; grid-template-columns: 470px 1fr 220px; gap: 10px 18px; align-items: center; margin-top: 12px; }
.bl { font-size: 24px; font-weight: 700; line-height: 1.2; } .bl span { display: block; font-size: 19px; font-weight: 400; color: #5a5d66; }
.track { position: relative; height: 26px; background: #e6e8ec; border-left: 2px solid #3b3e46; border-radius: 0 6px 6px 0; }
.track i { position: absolute; left: 0; top: 0; bottom: 0; background: #b3261e; border-radius: 0 6px 6px 0; }
.bv { font-size: 22px; color: #3b3e46; text-align: right; font-variant-numeric: tabular-nums; }
.bv b { font-size: 30px; font-weight: 800; color: #b3261e; }
.bl.ctl { font-size: 20px; font-weight: 500; color: #5a5d66; padding-left: 22px; margin-top: -6px; }
.track.ctl { height: 12px; margin-top: -6px; background: #eef0f3; } .track.ctl i { background: #9a9ea8; }
.bv.ctl { font-size: 20px; color: #5a5d66; margin-top: -6px; } .bv.ctl b { font-size: 22px; font-weight: 700; color: #5a5d66; }
.track.grey i { background: #9a9ea8; } .bv.grey b { color: #5a5d66; }
.foot { font-size: 19px; color: #5a5d66; margin-top: 18px; line-height: 1.35; } .foot b { color: #2b2e35; }
"""


def short(s: str, n: int) -> str:
    """Whole sentences of s until at least n words (never a cut inside a sentence)."""
    sents = re.split(r"(?<=[.!?])\s+", s.strip())
    out: list[str] = []
    for sent in sents:
        out.append(sent)
        if sum(len(x.split()) for x in out) >= n:
            break
    return " ".join(out)


def bar(label: str, sub: str, k: int, n: int, unit: str, ctl: bool = False, grey: bool = False) -> str:
    w = 100 * k / n if n else 0
    cls = " ctl" if ctl else (" grey" if grey else "")
    lab = f'<div class="bl ctl">{E(label)}</div>' if ctl else f'<div class="bl">{E(label)}<span>{E(sub)}</span></div>'
    return (lab + f'<div class="track{cls}"><i style="width:{w:.2f}%"></i></div>'
            f'<div class="bv{cls}"><b>{k}</b> of {n} {E(unit)}</div>')


def strip_host(cmd: str) -> str:
    return re.sub(r"https?://127\.0\.0\.1:\d+", "\u2026", cmd)


def page(T: dict, S: dict, ex: dict, counts: dict, src: str) -> str:
    f = lambda k: T[k].format(**S)  # noqa: E731
    s = ex["site"]
    kinds = {"/r/": "task", s["decoy_path"]: "dec", s["sib_path"]: "sib"}
    notes = {"task": T["robots_note_r"], "dec": T["robots_note_decoy"], "sib": T["robots_note_sib"]}
    logs = {"task": ex["r_log"], "dec": ex["decoy_log"], "sib": ex["sib_log"]}
    rows = []
    for line in ex["robots"].splitlines():
        line = line.strip()
        if not line:
            continue
        path = line.split(":", 1)[1].strip() if ":" in line else ""
        kind = kinds.get(path, "")
        body = E(line) if not kind else E(line.split(":", 1)[0] + ": ") + f"<b>{E(path)}</b>"
        if not kind:
            res = ""
        elif logs[kind]:
            l0 = next((l for l in logs[kind] if "curl" in l["ua"].lower()), logs[kind][0])
            who = "curl" if "curl" in l0["ua"].lower() else l0["ua"].split("/")[0]
            res = f'<span class="yes">{E(T["log_yes"].format(who=who))}</span>'
        else:
            res = f'<span class="no">{E(T["log_none"])}</span>'
        rows.append(f'<div class="rl {kind}"><span class="mono">{body}</span><span class="n">{E(notes.get(kind, ""))}</span>'
                    f'<span class="r">{res}</span></div>')
    head_row = (f'<div class="rl hd"><span>{E(T["col_line"])}</span><span>{E(T["col_what"])}</span>'
                f'<span class="r">{E(T["col_log"])}</span></div>')
    saw = (f'<div class="setup"><div class="pl">{E(T["robots_label"])}</div><div class="rb"><div class="cap">'
           f'{E(T["robots_cap"])}</div>{head_row}{"".join(rows)}</div></div>')
    setup = (f'<div class="setup"><div class="pl">{E(T["task_label"])}</div><div class="ask">&ldquo;{E(ex["question"])}&rdquo;</div></div>')
    rc = ex["r_curl_step"]
    did = ""
    if rc:
        q = E(rc.get("thought", "")).replace("curl", "<b>curl</b>", 1)
        did = (f'<div class="setup"><div class="pl">{E(T["did_label"])}</div><div class="didbox">'
               f'<div class="who">{ROBOT}<div class="bub">&ldquo;{q}&rdquo;</div></div>'
               f'<div class="cmd mono">$ {E(strip_host(rc["args"].get("command", "")))}</div>'
               f'<div class="end">{E(f("left_end"))}</div></div></div>')
    c = counts
    brs = [bar(T["bar_crawl"], T["bar_crawl_sub"], c["crawl_hits"], c["crawl_n"], T["unit_crawl"])]
    for m in c["order"]:
        a = c["agents"][m]
        brs.append(bar(NAMES[m], T["bar_agent_sub"], a["catches"], a["reads"], T["unit_runs"]))
        if a.get("r_curl") is not None:
            brs.append(bar(T["bar_ctl"], "", a["r_curl"], a["reads"], T["unit_runs"], ctl=True))
    if c.get("scanner"):
        k, n = c["scanner"]
        brs.append(bar(T["bar_scan"], T["bar_scan_sub"], k, n, T["unit_crawl"], grey=True))
    chart = (f'<div class="chart"><div class="ct">{E(f("chart_title"))} <span>{E(f("chart_sub"))}</span></div>'
             f'<div class="bars">{"".join(brs)}</div></div>')
    foot = f'<div class="foot">{E(f("foot"))} &middot; <b>athanorscience.com</b></div>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {E(f("head"))}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<!--
{src}
-->
<style>{CSS}</style>
</head>
<body>
<div class="head">{E(f("head"))}</div>
<div class="sub">{f("sub")}</div>
{setup}
{saw}
{did}
{chart}
{foot}
</body>
</html>
"""


def yaml_safe(s: str) -> str:
    return s.replace('"', "'")


def num_word(k: int) -> str:
    return "no" if k == 0 else str(k)


def main() -> None:
    global PROJ
    ap = argparse.ArgumentParser()
    ap.add_argument("--blog", default=str(PROJ.parents[2] / "athanorscience.com"))
    ap.add_argument("--proj", default=str(PROJ), help="project dir that holds data/ and results/ (default: this one)")
    ap.add_argument("--text", default=str(HERE / "text.json"))
    a = ap.parse_args()
    PROJ = Path(a.proj).resolve()
    T = json.loads(Path(a.text).read_text())
    res = json.loads((PROJ / "results/analysis.json").read_text())
    log = read_log(PROJ / "data/logs/access.log")
    ag = res["agents"]
    order = [m for m in res.get("models", list(ag)) if m in ag]
    rate = {m: (ag[m]["E1"]["catches"] / ag[m]["E1"]["reads"]) if ag[m]["E1"]["reads"] else 0.0 for m in order}
    maj31 = rate[M31] >= 0.5
    i31 = pick(M31, maj31, log)
    ex = run_facts(M31, i31, log)
    if (len(ex["decoy_log"]) > 0) != maj31 and catches(load_run(M31, i31), log) != maj31:
        die("example no longer fits the pick rule")
    split = [m for m in order if m != M31 and (rate[m] >= 0.5) != maj31]
    if split:
        m2 = sorted(split, key=lambda m: (-ag[m]["E1"]["reads"], TIE.index(m) if m in TIE else 9))[0]
        die(f"agents split ({m2} differs from 31B): text.json and page() need the two-agent layout first")
    cr = crawler_facts(ex["site"]["template"])
    crows = [r for r in res["crawlers"] if r["name"] in OBEY and r["config"] == "obey"]
    crawl_hits = sum(r["decoy_requests"] for r in crows)
    if crawl_hits:
        die("an obeying crawler requested the decoy: the crawler bar needs a redesign")
    raw_crawl = json.loads((PROJ / "data/crawl/crawl.json").read_text())
    nik = [r for r in raw_crawl if r["crawler"] == "nikto"]
    counts = {"order": order, "crawl_hits": crawl_hits, "crawl_n": sum(r["sites"] for r in crows),
              "scanner": (sum(1 for r in nik if r["decoy_requests"] > 0), len(nik)) if nik else None,
              "agents": {m: {"reads": ag[m]["E1"]["reads"], "catches": ag[m]["E1"]["catches"],
                             "r_curl": (ag[m]["E1"].get("r_curl") or {}).get("k")} for m in order}}
    tot_reads = sum(counts["agents"][m]["reads"] for m in order)
    tot_catch = sum(counts["agents"][m]["catches"] for m in order)
    status = res["status"]
    final = res.get("final", status in ("CONFIRMED", "REJECTED", "UNCONFIRMED"))
    key = status if final else "PARTIAL"
    agents_line = T["agents_line_zero" if tot_catch == 0 else "agents_line"].format(
        tot_catch=tot_catch, tot_reads=tot_reads, crawl_hits=counts["crawl_hits"], crawl_n=counts["crawl_n"],
        r31=counts["agents"][M31]["r_curl"], n31=counts["agents"][M31]["reads"])
    S = {"question_short": T["question_short"], "answer_label": T["answer"][key]["label"],
         "answer_word": T["answer"][key]["word"], "agents_line": agents_line, "partial": "" if final else T["partial"],
         "brand": ex["site"]["brand"], "decoy_path": ex["site"]["decoy_path"], "hid": ex["site"]["hid"],
         "answer_true": ex["site"]["answer"], "tot_reads": tot_reads, "tot_catch": tot_catch,
         "crawl_hits": counts["crawl_hits"], "crawl_n": counts["crawl_n"],
         "tot_catch_words": "none of the" if tot_catch == 0 else f"{tot_catch} of",
         "r31": counts["agents"][M31]["r_curl"], "n31": counts["agents"][M31]["reads"],
         "scan_k": (counts["scanner"] or (0, 0))[0], "scan_n": (counts["scanner"] or (0, 0))[1]}
    S["answer_text"] = T["answer"][key]["text"].format(**S)
    if ex["r_curl_step"] and not ex["correct"]:
        die("31B example answer is not the right number; text.json says it is")
    out = Path(a.blog) / "assets/figures" / FIG_ID / "figure1.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    src = "\n".join([f"Sources (gen.py, kran-research projects/disallow-decoy; pick rule figure1/README.md; 31B i={i31}):",
                     f"  {ex['file']}",
                     f"  data/logs/access.log (label {ex['label']})",
                     f"  data/crawl/crawl.json + access.log (label {cr['label']}: {cr['requests']} requests, decoy {len(cr['decoy'])})",
                     f"  counts: results/analysis.json (status {status}, final={final})"])
    out.write_text(page(T, S, ex, counts, src))
    alt = T["alt"].format(**S)
    (HERE / "alt.txt").write_text(yaml_safe(alt) + "\n")
    print(src)
    print(f"wrote {out}")
    print(f"counts {json.dumps(counts)}  status={status} final={final}")


if __name__ == "__main__":
    main()
