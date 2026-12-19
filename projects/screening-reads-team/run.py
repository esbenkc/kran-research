"""Check every number of the post and rebuild the main figure. No model calls, no per-startup rows.

    uv run python projects/screening-reads-team/run.py

Two modes, picked by what is on disk:
- live  (the lab's own machine, SRC_MD and SRC_JSON set to the two private source folders): reads the two aggregate
        result JSON files and the RESULT/PREDICTION notes, extracts the post's numbers, compares the notes against the
        JSON, and rewrites results/numbers.json.
- clone (a clean clone, no SRC_MD/SRC_JSON): reads the committed results/numbers.json.
Both modes then run the same internal checks on the numbers (pair lattice, count sums, frozen rules, predictions,
interval plausibility) and write figures/screening-reads-team/data.json and VERIFY.md.

The script never opens the per-startup files. numbers.json holds only the aggregates that the post uses.
Private-source text is never copied: a number carries its source as "file:line" or "file:json.path".
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from lib import figure  # noqa: E402

FIG_ID = "screening-reads-team"
MD_DIR = Path(os.environ.get("SRC_MD", "/nonexistent"))  # folder with the RESULT/PREDICTION notes and the run scripts
JS_DIR = Path(os.environ.get("SRC_JSON", "/nonexistent"))  # folder with the two aggregate result JSON files
PA, PR = "v7-pitch-alone-result.json", "v7-prospective-result.json"
RES_PA, RES_PR = "RESULT-v7-pitch-alone.md", "RESULT-v7-prospective.md"
PRE_PR, PRE_PA, PRE_IN = "PREDICTION-v7-prospective.md", "PREDICTION-v7-pitch-alone.md", "PREDICTION-v7-inbound.md"
# sha256 of the three frozen prediction files, taken 2026-12-18 21:08 PST. A later edit of a file fails the check.
PIN = {
    PRE_PR: "0cd25a018089f40bec16f498fe72789b326f5081088dd29146be71530fe65c50",
    PRE_PA: "8b8d8f1ab5cb9ca1833891a69e3a3a5a7a135974d903b0925828afc6bb0f11b3",
    PRE_IN: "039b6399aab2f4bfa4df7278062c085efaabdc2cfe96b82d8bb2ecaf2aca1299",
}
# The two result notes as they stood when the post was ordered (21:07). The pitch-alone notes got a post hoc section
# appended at 21:09:54 (a memo recount on a new cut). The post does not use it: we read the pinned first 36 lines only.
PIN_RES = {
    RES_PR: ("de73425d9c60c04de1dd610b6de781a47cc03cb3110c17573a781d1bae16f06b", 14),
    RES_PA: ("9e9563ba5ecceee5c4939d83520bd41f58b83ba63221615ba75abec0f6b613ad", 36),
}

# JSON numbers the post uses: key -> (file, path). A path ending in [0]/[1] picks an interval end.
JSON_KEYS = {
    "n": (PA, "n"), "go": (PA, "go"),
    "logged.auc": (PA, "p.auc"), "logged.lo": (PA, "p.ci[0]"), "logged.hi": (PA, "p.ci[1]"),
    "chat.auc": (PA, "R.auc"), "chat.lo": (PA, "R.ci[0]"), "chat.hi": (PA, "R.ci[1]"),
    "nochat.auc": (PA, "A.auc"), "nochat.lo": (PA, "A.ci[0]"), "nochat.hi": (PA, "A.ci[1]"),
    "pitch.auc": (PA, "B.auc"), "pitch.lo": (PA, "B.ci[0]"), "pitch.hi": (PA, "B.ci[1]"),
    "drop.d": (PA, "R-B.d"), "drop.lo": (PA, "R-B.ci[0]"), "drop.hi": (PA, "R-B.ci[1]"),
    "drop_nochat.d": (PA, "R-A.d"), "drop_nochat.lo": (PA, "R-A.ci[0]"), "drop_nochat.hi": (PA, "R-A.ci[1]"),
    "rebuild.d": (PA, "p-R.d"), "rebuild.lo": (PA, "p-R.ci[0]"), "rebuild.hi": (PA, "p-R.ci[1]"),
    "strict.n": (PA, "strict.n"),
    "strict.logged.auc": (PA, "strict.p.auc"),
    "strict.chat.auc": (PA, "strict.R.auc"), "strict.chat.lo": (PA, "strict.R.ci[0]"), "strict.chat.hi": (PA, "strict.R.ci[1]"),
    "strict.nochat.auc": (PA, "strict.A.auc"),
    "strict.pitch.auc": (PA, "strict.B.auc"), "strict.pitch.lo": (PA, "strict.B.ci[0]"), "strict.pitch.hi": (PA, "strict.B.ci[1]"),
    "memo48.n": (PA, "memo.n"), "memo48.memo": (PA, "memo.memo"), "memo48.pitch": (PA, "memo.B"),
    "memo48.gap.lo": (PA, "memo.B-memo_ci[0]"), "memo48.gap.hi": (PA, "memo.B-memo_ci[1]"),
    "empty.n": (PA, "B_empty_packets"),
    "material.n": (PA, "B_nonempty.n"), "material.go": (PA, "B_nonempty.go"),
    "material.pitch.auc": (PA, "B_nonempty.auc"), "material.chat.auc": (PA, "B_nonempty.R_same"),
    "first.n": (PR, "main.n"), "first.go": (PR, "main.go"),
    "first.auc": (PR, "main.auc"), "first.lo": (PR, "main.ci[0]"), "first.hi": (PR, "main.ci[1]"),
    "first.strict.n": (PR, "strict.n"), "first.strict.invest": (PR, "strict.invest"), "first.strict.auc": (PR, "strict.auc"),
    "first.memo.go": (PR, "memo.go"),
    "ai_go.n": (PR, "precision.ai_go"), "ai_go.share_go": (PR, "precision.go_among_ai_go"),
    "ai_no.n": (PR, "precision.ai_no"), "ai_no.share_go": (PR, "precision.go_among_ai_no"),
    "base_rate": (PR, "precision.base_rate"),
    "button.presses": (PR, "button.presses"), "button.startups": (PR, "button.startups"), "button.people": (PR, "button.actors"),
}

F = r"(-?\+?\d+[.,]\d+)"
# Numbers that exist only in the notes, or that the notes repeat: (file, regex, keys). \s+ lets a match cross a line.
MD_KEYS = [
    (RES_PA, rf"R with chat \(rebuilt\): AUC {F} \({F}-{F}\)", ["chat.auc", "chat.lo", "chat.hi"]),
    (RES_PA, rf"Logged original {F}", ["logged.auc"]),
    (RES_PA, rf"A no team chat: {F} \({F}-{F}\)", ["nochat.auc", "nochat.lo", "nochat.hi"]),
    (RES_PA, rf"B pitch alone \(founder material only\): {F} \({F}-{F}\)", ["pitch.auc", "pitch.lo", "pitch.hi"]),
    (RES_PA, rf"R - B = {F} \({F}-{F}\)", ["drop.d", "drop.lo", "drop.hi"]),
    (RES_PA, rf"Strict invest/pass n=(\d+): R {F}, A {F}, B {F}", ["strict.n", "strict.chat.auc", "strict.nochat.auc", "strict.pitch.auc"]),
    (RES_PA, rf"Memo, (\d+) startups: memo {F}, B {F} \(B - memo {F}\.\.{F}\)", ["memo48.n", "memo48.memo", "memo48.pitch", "memo48.gap.lo", "memo48.gap.hi"]),
    (RES_PA, r"(\d+) of 69 packets hold no founder material", ["empty.n"]),
    (RES_PA, r"(\d+) of those 23 are GO", ["empty.go"]),
    (RES_PA, rf"gives\s+them ~{F}", ["empty.score_about"]),
    (RES_PA, rf"On the (\d+) with founder material \((\d+) GO\): B {F} \({F}-{F}\),\s+R {F}, R - B {F}\.\.{F}",
     ["material.n", "material.go", "material.pitch.auc", "material.pitch.lo", "material.pitch.hi", "material.chat.auc",
      "material.drop.lo", "material.drop.hi"]),
    (RES_PA, r"(\d+) of 10 have team messages", ["top10.outcome_in_chat"]),
    (RES_PA, r"(\d+) of 10 were already investments before T", ["top10.already_invested"]),
    (RES_PA, r"only (\d+) of 69\s+survive", ["first_packets_kept"]),
    (RES_PA, r"\((\d+) new sonnet calls, (\d+) identical prompts from cache\), (\d+) errors", ["calls.new", "calls.cached", "calls.errors"]),
    (RES_PR, r"(\d+) got a team decision afterwards \((\d+) GO, (\d+) NO\)", ["n", "go", "no"]),
    (RES_PR, r"shadowed since (\d+)/(\d+)", ["scoring.since.day", "scoring.since.month"]),
    (RES_PR, rf"MAIN: AUC of p_conv_plus vs GO/NO = {F} \(95% {F}-{F}\)", ["first.auc", "first.lo", "first.hi"]),
    (RES_PR, r"Only (\d+) labelled packets have no team messages", ["stored.no_chat_packets"]),
    (RES_PR, r"(\d+) presses, (\d+) startups, (\d+) people", ["button.presses", "button.startups", "button.people"]),
    (PRE_PR, rf"## My prediction\s+AUC {F}-{F}", ["pred1.auc.lo", "pred1.auc.hi"]),
    (PRE_PR, rf'"Useful ranking": point estimate >= {F} AND lower end > {F}', ["rule.useful.auc", "rule.useful.lo"]),
    (PRE_PR, r"\((\d+) draws, seed (\d+)\)", ["boot.draws", "boot.seed"]),
    (PRE_PA, rf"R {F}-{F}\. A {F}-{F}\. B {F}-{F}",
     ["pred2.chat.lo", "pred2.chat.hi", "pred2.nochat.lo", "pred2.nochat.hi", "pred2.pitch.lo", "pred2.pitch.hi"]),
    (PRE_PA, rf"paired bootstrap interval of R - B excludes 0 AND B < {F}", ["rule.reads_team.pitch_below"]),
    (PRE_PA, r"(\d+) of 69 packets hold team messages", ["stored.chat_packets"]),
    (PRE_PA, r"only (\d+) of 69 stored packets are the packet of\s+the FIRST decision", ["first_packets_kept"]),
    (PRE_PA, rf"R differs from the logged\s+scores by more than {F} AUC", ["rule.rebuild.max"]),
    (PRE_IN, r"\(a\) (\d+) labelled startups in the set with at least (\d+) GO and (\d+) NO", ["next.stop.n", "next.stop.go", "next.stop.no"]),
    (PRE_IN, r"\(b\) (\d{4}-\d{2}-\d{2})", ["next.stop.date"]),
    (PRE_IN, rf"AUC >= {F} AND lower end > {F}", ["next.rule.auc", "next.rule.lo"]),
    (PRE_IN, rf"## My prediction\s+AUC {F}-{F}", ["next.pred.lo", "next.pred.hi"]),
]

OUT: list[str] = []
FAILS: list[str] = []


def say(line: str = "") -> None:
    OUT.append(line)
    print(line)


def check(name: str, ok: bool, detail: str) -> None:
    say(f"{'OK  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILS.append(name)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dig(obj, path: str):
    for part in path.split("."):
        m = re.fullmatch(r"(.+)\[(\d)\]", part)
        obj = obj[m.group(1)][int(m.group(2))] if m else obj[part]
    return obj


def num(s: str):
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    s = s.replace(",", ".").lstrip("+")
    return float(s) if "." in s else int(s)


def clock(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(ts))


def live() -> dict:
    """Read the private sources. Returns {"numbers": {key: {"v", "src"}}, "files": {...}}."""
    say("## 1. Sources (live mode: private files read here, never copied)")
    js = {f: json.loads((JS_DIR / f).read_text()) for f in (PA, PR)}
    md = {f: (MD_DIR / f).read_text() for f in (RES_PA, RES_PR, PRE_PR, PRE_PA, PRE_IN)}
    for f, (pin, lines) in PIN_RES.items():
        head = "".join(md[f].splitlines(keepends=True)[:lines])
        ok = hashlib.sha256(head.encode()).hexdigest() == pin
        check(f"pin {f}", ok, f"lines 1-{lines} have sha256 {pin[:16]}" + ("" if head == md[f] else f"; {md[f].count(chr(10)) - lines} later lines (added after the post was ordered) are not read"))
        md[f] = head
    N: dict = {}
    for key, (f, path) in JSON_KEYS.items():
        N[key] = {"v": dig(js[f], path), "src": f"{f}:{path}"}
    say(f"{len(JSON_KEYS)} numbers read from the two result JSON files.")
    say()
    say("## 2. Notes against JSON (every number the notes repeat must equal the JSON)")
    n_same = n_new = 0
    for f, rx, keys in MD_KEYS:
        m = re.search(rx.replace(" ", r"\s+"), md[f])
        if not m:
            check(f"find {keys[0]}", False, f"pattern not found in {f}")
            continue
        line = md[f].count("\n", 0, m.start()) + 1
        for key, raw in zip(keys, m.groups()):
            v = num(raw)
            if key in N and N[key]["src"].split(":")[0] in (PA, PR):
                same = abs(float(v) - float(N[key]["v"])) < 1e-9
                n_same += same
                if not same:
                    check(f"notes = JSON {key}", False, f"{f}:{line} says {v}, {N[key]['src']} says {N[key]['v']}")
            elif key in N:
                same = N[key]["v"] == v
                if not same:
                    check(f"notes agree {key}", False, f"{f}:{line} says {v}, {N[key]['src']} says {N[key]['v']}")
            else:
                N[key] = {"v": v, "src": f"{f}:{line}", "notes_only": f in (RES_PA, RES_PR)}
                n_new += 1
    check("notes = JSON", not FAILS, f"{n_same} numbers that the notes repeat equal the JSON; {n_new} more numbers come from the notes and the frozen prediction files")
    log = (MD_DIR / "run_pitch_alone.log").read_text()
    m = re.search(r"errors (\d+) .*'calls': (\d+), 'cached': (\d+)", log)
    calls = m and [int(x) for x in m.groups()] == [N["calls.errors"]["v"], N["calls.new"]["v"], N["calls.cached"]["v"]]
    check("run log = notes (model calls)", bool(calls), "new calls, cached calls and errors in run_pitch_alone.log equal the notes")
    for k in ("calls.new", "calls.cached", "calls.errors"):
        N[k]["notes_only"] = False
    say()
    say("## 3. Freeze order (local file times; no external timestamp exists)")
    files = {}
    for f in (PRE_PR, PRE_PA, PRE_IN, RES_PR, RES_PA):
        st = (MD_DIR / f).stat()
        files[f] = {"sha256": sha(MD_DIR / f), "mtime": clock(st.st_mtime), "birth": clock(st.st_birthtime), "ctime": clock(st.st_ctime), "_m": st.st_mtime}
    for f in (PA, PR):
        st = (JS_DIR / f).stat()
        files[f] = {"sha256": sha(JS_DIR / f), "mtime": clock(st.st_mtime), "birth": clock(st.st_birthtime), "_m": st.st_mtime}
    for f in ("run_prospective.py", "run_pitch_alone.py", "run_pitch_alone.log"):
        st = (MD_DIR / f).stat()
        files[f] = {"sha256": sha(MD_DIR / f), "mtime": clock(st.st_mtime), "birth": clock(st.st_birthtime), "_m": st.st_mtime, "_b": st.st_birthtime}
    for f in (PRE_PR, PRE_PA, PRE_IN):
        check(f"pin {f}", files[f]["sha256"] == PIN[f], f"sha256 {files[f]['sha256'][:16]} = pin, mtime {files[f]['mtime']} = birth: "
              f"{files[f]['mtime'] == files[f]['birth']}, inode change {files[f]['ctime'][11:19]}")
    check("first prediction before first result", files[PRE_PR]["_m"] < files[PR]["_m"],
          f"{files[PRE_PR]['mtime']} < {files[PR]['mtime']} ({files[PR]['_m'] - files[PRE_PR]['_m']:.0f} s)")
    check("second prediction before the second run started", files[PRE_PA]["_m"] < files["run_pitch_alone.log"]["_b"],
          f"{files[PRE_PA]['mtime']} < run log birth {files['run_pitch_alone.log']['birth']} < result {files[PA]['mtime']}")
    check("first result before second prediction", files[PR]["_m"] < files[PRE_PA]["_m"], "the pitch-alone rule was written after its author saw the 0.818 result (stated in the prediction)")
    check("next test frozen after both results", files[PRE_IN]["_m"] > files[PA]["_m"], f"{files[PRE_IN]['mtime']}")
    late = files["run_prospective.py"]["_m"] - files[PRE_PR]["_m"]
    say(f"NOTE run_prospective.py was last saved {late:.1f} s after the first prediction and "
        f"{files[PR]['_m'] - files['run_prospective.py']['_m']:.1f} s before its result. Order holds; the script was not frozen with the prediction.")
    say(f"NOTE {PRE_PR}: content time {files[PRE_PR]['mtime'][11:19]}, but its inode changed at {files[PRE_PR]['ctime'][11:19]} "
        f"(a rename or permission change), {'after' if files[PRE_PR]['ctime'] > files[PR]['mtime'] else 'before'} the first result. Only the local content time puts this prediction first.")
    say(f"NOTE {RES_PA} was edited after the post was ordered (mtime {files[RES_PA]['mtime']}): a memo recount on a new cut. The post does not use it.")
    for v in files.values():
        v.pop("_m", None), v.pop("_b", None)
    return {"numbers": N, "files": files, "meta": {"notes_equal_json": n_same, "json_numbers": len(JSON_KEYS)}}


def lattice(auc: float, pos: int, neg: int, dp: int = 3) -> list[float]:
    """An AUC over pos x neg pairs with ties at 0.5 is k / (2 pos neg). Return every k/2 that rounds to auc."""
    P = pos * neg
    return [k / 2 for k in range(2 * P + 1) if abs(round(k / (2 * P), dp) - auc) < 1e-9]


def hanley(auc: float, pos: int, neg: int) -> tuple[float, float]:
    """Hanley-McNeil 1982 normal interval: a rows-free yardstick for a bootstrap interval."""
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    se = math.sqrt((auc * (1 - auc) + (pos - 1) * (q1 - auc * auc) + (neg - 1) * (q2 - auc * auc)) / (pos * neg))
    return auc - 1.96 * se, auc + 1.96 * se


def internal(N: dict) -> None:
    v = lambda k: N[k]["v"]
    say()
    say("## 4. Counts")
    no = v("n") - v("go")
    same_first = all(v(a) == v(b) for a, b in (("logged.auc", "first.auc"), ("logged.lo", "first.lo"), ("logged.hi", "first.hi"), ("n", "first.n"),
                                               ("go", "first.go"), ("strict.n", "first.strict.n"), ("strict.logged.auc", "first.strict.auc")))
    check("two result files agree", same_first, "logged score with interval, n, go count and strict set are the same in both result JSON files")
    check("69 = 50 go + 19 no", (v("n"), v("go"), no, v("no")) == (69, 50, 19, 19), f"n {v('n')}, go {v('go')}, no {no}")
    for k in ("no", "empty.go"):  # both follow from JSON counts (checked here and two lines down)
        N[k]["notes_only"] = False
    go_yes, go_no = round(v("ai_go.n") * v("ai_go.share_go")), round(v("ai_no.n") * v("ai_no.share_go"))
    check("machine go/no split", v("ai_go.n") + v("ai_no.n") == v("n") and go_yes + go_no == v("go"),
          f"machine said go for {v('ai_go.n')} ({go_yes} went ahead = {go_yes / v('ai_go.n'):.1%}), no for {v('ai_no.n')} ({go_no} went ahead); "
          f"{go_yes}+{go_no}={v('go')}; base rate {v('go') / v('n'):.3f} = {v('base_rate')}")
    check("packets without founder material", v("empty.n") + v("material.n") == v("n") and v("go") - v("material.go") == v("empty.go"),
          f"{v('empty.n')} + {v('material.n')} = {v('n')}; go among the {v('empty.n')}: {v('go')} - {v('material.go')} = {v('empty.go')}")
    check("stored packets with team chat", v("stored.chat_packets") + v("stored.no_chat_packets") == v("n"),
          f"{v('stored.chat_packets')} + {v('stored.no_chat_packets')} = {v('n')} (counted on the stored packets, which hold later items too: not the count at the first decision)")
    check("strict subset", v("strict.n") == 26 and v("first.strict.invest") == 13, f"{v('strict.n')} = {v('first.strict.invest')} invest + {v('strict.n') - v('first.strict.invest')} pass")
    check("memo comparison (same 48)", v("memo48.gap.lo") < 0 < v("memo48.gap.hi"),
          f"memo {v('memo48.memo')}, pitch alone {v('memo48.pitch')}, gap {v('memo48.pitch') - v('memo48.memo'):+.3f} "
          f"(interval {v('memo48.gap.lo')} to {v('memo48.gap.hi')} holds 0): no difference shown")
    check("model calls", v("calls.new") + v("calls.cached") == 3 * v("n") and v("calls.errors") == 0,
          f"{v('calls.new')} new + {v('calls.cached')} cached = 3 views x {v('n')} = {3 * v('n')}; errors {v('calls.errors')}")

    say()
    say("## 5. Pair lattice (an AUC over P go and N no startups must equal k/(2PN); needs no rows)")
    inv = v("first.strict.invest")
    sets = {"all": (v("go"), no), "strict": (inv, v("strict.n") - inv), "memo48": (v("first.memo.go"), v("memo48.n") - v("first.memo.go")),
            "material": (v("material.go"), v("material.n") - v("material.go"))}
    aucs = [("logged.auc", "all", 3), ("chat.auc", "all", 3), ("nochat.auc", "all", 3), ("pitch.auc", "all", 3),
            ("strict.logged.auc", "strict", 3), ("strict.chat.auc", "strict", 3), ("strict.nochat.auc", "strict", 3), ("strict.pitch.auc", "strict", 3),
            ("memo48.memo", "memo48", 3), ("memo48.pitch", "memo48", 3), ("material.pitch.auc", "material", 3), ("material.chat.auc", "material", 3)]
    for key, s, dp in aucs:
        p, n = sets[s]
        ks = lattice(v(key), p, n, dp)
        check(f"lattice {key}", bool(ks), f"{v(key)} = {ks[0] if ks else '?'}/{p * n} pairs" + (f" (or {len(ks) - 1} more)" if len(ks) > 1 else ""))
    # How much the lattice can catch: the share of all 3-decimal values that sit on each set's lattice by chance.
    chance = {s: len({round(k / (2 * p * n), 3) for k in range(2 * p * n + 1)}) / 1001 for s, (p, n) in sets.items()}
    joint = math.prod(chance[s] for _, s, _ in aucs)
    say("NOTE power of this check: a made-up 3-decimal AUC passes by chance with probability "
        + ", ".join(f"{chance[s]:.2f} ({s}, {p * n} pairs)" for s, (p, n) in sets.items())
        + f". Only the strict subset has real power. All {len(aucs)} passing by chance: {joint:.3f}.")

    say()
    say("## 6. Intervals and differences")
    for a in ("logged", "chat", "nochat", "pitch", "strict.chat", "strict.pitch", "material.pitch", "drop"):
        mid = v(a + ".auc") if a != "drop" else v("drop.d")
        check(f"interval holds point {a}", v(a + ".lo") <= mid <= v(a + ".hi"), f"{v(a + '.lo')} <= {mid} <= {v(a + '.hi')}")
    for d, a, b in (("drop.d", "chat.auc", "pitch.auc"), ("drop_nochat.d", "chat.auc", "nochat.auc"), ("rebuild.d", "logged.auc", "chat.auc")):
        check(f"difference {d}", abs(v(a) - v(b) - v(d)) < 0.0011, f"{v(a)} - {v(b)} = {v(a) - v(b):.3f} vs reported {v(d)}")
    check("strict drop (no interval exists)", True, f"{v('strict.chat.auc')} - {v('strict.pitch.auc')} = {v('strict.chat.auc') - v('strict.pitch.auc'):.3f}; "
          f"the two strict intervals overlap ({v('strict.chat.lo')}-{v('strict.chat.hi')} and {v('strict.pitch.lo')}-{v('strict.pitch.hi')}): no tested claim")
    # Yardstick: Hanley-McNeil against the 6 bootstrap intervals that the JSON holds, then the one that only the notes hold.
    worst = 0.0
    for a, s in (("logged", "all"), ("chat", "all"), ("nochat", "all"), ("pitch", "all"), ("strict.chat", "strict"), ("strict.pitch", "strict")):
        lo, hi = hanley(v(a + ".auc"), *sets[s])
        worst = max(worst, abs(lo - v(a + ".lo")), abs(hi - v(a + ".hi")))
    lo, hi = hanley(v("material.pitch.auc"), *sets["material"])
    gap = max(abs(lo - v("material.pitch.lo")), abs(hi - v("material.pitch.hi")))
    check("notes-only interval is plausible", gap <= worst + 0.01,
          f"46-startup interval {v('material.pitch.lo')}-{v('material.pitch.hi')} vs Hanley-McNeil {lo:.3f}-{min(hi, 1):.3f}: worst end gap {gap:.3f}; "
          f"the 6 JSON intervals differ from Hanley-McNeil by at most {worst:.3f}. NOT rebuilt from rows.")
    # Monte Carlo error of the drop's lower end: percentile 2.5 of `draws` draws, drop taken as normal.
    sd = (v("drop.hi") - v("drop.lo")) / 3.92
    dens = math.exp(-1.96 ** 2 / 2) / math.sqrt(2 * math.pi) / sd
    mc = math.sqrt(0.025 * 0.975 / v("boot.draws")) / dens
    check("drop lower end vs bootstrap seed", v("drop.lo") - 3 * mc > 0, f"lower end {v('drop.lo')}, Monte Carlo SE of that end with {v('boot.draws')} draws = {mc:.4f} "
          f"({v('drop.lo') / mc:.1f} SE above 0): another bootstrap seed would not move it to 0")
    unp = math.sqrt(((v("chat.hi") - v("chat.lo")) / 3.92) ** 2 + ((v("pitch.hi") - v("pitch.lo")) / 3.92) ** 2)
    say(f"NOTE unpaired yardstick: drop {v('drop.d')} +- {1.96 * unp:.3f} = {v('drop.d') - 1.96 * unp:.3f} to {v('drop.d') + 1.96 * unp:.3f}; "
        f"the paired interval {v('drop.lo')}-{v('drop.hi')} is {(v('drop.hi') - v('drop.lo')) / (3.92 * unp):.2f} of that width. "
        f"The model itself was rerun once: rebuilt vs logged differ by {v('rebuild.d')} ({v('rebuild.lo')}..{v('rebuild.hi')}), close to the drop's lower end {v('drop.lo')}.")

    say()
    say("## 7. Frozen rules, evaluated again from the numbers")
    u_auc, u_lo, below = v("rule.useful.auc"), v("rule.useful.lo"), v("rule.reads_team.pitch_below")
    check("rule 1 'useful ranking' (first run, logged score)", v("first.auc") >= u_auc and v("first.lo") > u_lo,
          f"{v('first.auc')} >= {u_auc} and lower end {v('first.lo')} > {u_lo}: reached")
    check("rebuild control", abs(v("rebuild.d")) <= v("rule.rebuild.max"), f"|logged - rebuilt| = {v('rebuild.d')} <= {v('rule.rebuild.max')}")
    check("rule 2 'pitch alone is a useful ranking'", not (v("pitch.auc") >= u_auc and v("pitch.lo") > u_lo), f"{v('pitch.auc')} < {u_auc}: not reached")
    check("rule 2 'reads the team, not the pitch'", v("drop.lo") > 0 and v("pitch.auc") < below,
          f"drop interval {v('drop.lo')}-{v('drop.hi')} excludes 0 and pitch alone {v('pitch.auc')} < {below}: met")
    check("next test is frozen, not a finding", v("next.rule.auc") == u_auc and v("next.rule.lo") == u_lo,
          f"same bar ({v('next.rule.auc')}, lower end > {v('next.rule.lo')}); stop at {v('next.stop.n')} labelled startups "
          f"(at least {v('next.stop.go')} go, {v('next.stop.no')} no) or {v('next.stop.date')}; predicted {v('next.pred.lo')}-{v('next.pred.hi')}")

    say()
    say("## 8. Predictions")
    hit = lambda x, a, b: v(a) <= v(x) <= v(b)
    preds = [("first run, logged score", "first.auc", "pred1.auc.lo", "pred1.auc.hi", False), ("with chat (rebuilt)", "chat.auc", "pred2.chat.lo", "pred2.chat.hi", True),
             ("no team chat", "nochat.auc", "pred2.nochat.lo", "pred2.nochat.hi", False), ("pitch alone", "pitch.auc", "pred2.pitch.lo", "pred2.pitch.hi", True)]
    for name, x, a, b, want in preds:
        check(f"prediction {name}", hit(x, a, b) == want, f"predicted {v(a)}-{v(b)}, got {v(x)}: {'hit' if hit(x, a, b) else 'MISSED'}")


def figure_data(N: dict) -> dict:
    v = lambda k: N[k]["v"]
    no, inv = v("n") - v("go"), v("first.strict.invest")
    row = lambda panel, view, label, a: {"panel": panel, "view": view, "label": label, "auc": v(a + ".auc"), "lo": v(a + ".lo"), "hi": v(a + ".hi")}
    return {
        "fixture": False,
        "title": "One frozen screening prompt ranks the same startups with and without the team's own chat",
        "subtitle": "Ranking accuracy (AUC) against the team's later go or no decision. Go means the team went ahead: a meeting, a deck request, "
                    "diligence or an investment. AUC is the chance that a go startup gets a higher score than a no startup. "
                    "0.5 is a coin flip, 1.0 is a perfect ranking.",
        "answer": f"With the team's chat in the packet: {v('chat.auc'):.3f}. With the founder's material alone: {v('pitch.auc'):.3f}. "
                  f"Drop {v('drop.d'):.3f} (95% interval {v('drop.lo'):.3f} to {v('drop.hi'):.3f}).",
        "xLabel": "Ranking accuracy (AUC)",
        "chance": 0.5, "chanceLabel": "chance",
        "bar": v("rule.useful.auc"), "barLabel": f"bar set before the run for a useful ranking ({v('rule.useful.auc'):.2f})",
        "keyLine": "95% bootstrap interval over startups",
        "views": [{"id": "chat", "label": "With team chat"}, {"id": "pitch", "label": "Pitch alone"}],
        "panels": [
            {"id": "all", "label": f"All {v('n')} startups ({v('go')} go, {no} no)"},
            {"id": "strict", "label": f"{v('strict.n')} clear invest or pass decisions ({inv} invested, {v('strict.n') - inv} passed)"},
        ],
        "rows": [
            row("all", "chat", "With team chat", "chat"), row("all", "pitch", "Pitch alone", "pitch"),
            row("strict", "chat", "With team chat", "strict.chat"), row("strict", "pitch", "Pitch alone", "strict.pitch"),
        ],
        "drop": {"d": v("drop.d"), "lo": v("drop.lo"), "hi": v("drop.hi")},
        "note": f"Pitch alone keeps only what the founder sent: mail, chat messages, deck and website. {v('empty.n')} of the {v('n')} packets then hold "
                f"nothing ({v('empty.go')} of those {v('empty.n')} got a go). The drop was tested on all {v('n')} startups only. "
                f"The {v('strict.n')} clear decisions have no tested drop.",
        "source": "An early-stage venture team's own deal flow. Model: Claude Sonnet 5.5, one call per packet, one prompt fixed before the decisions.",
    }


def proof_matrix(N: dict, files: dict, meta: dict, power: str) -> str:
    """proof-matrix.md: one row per cell. Every number comes from numbers.json; the source column says who can rebuild it."""
    v = lambda k: N[k]["v"]
    ci = lambda a: f"{v(a + '.auc')} ({v(a + '.lo')} to {v(a + '.hi')})"
    t = lambda f, k="mtime": files[f][k][11:19]
    tamper = HERE / "results" / "tamper_test.txt"
    tam = tamper.read_text().strip().splitlines()[-1].removeprefix("tamper test: ") if tamper.exists() else "not run"
    cp = HERE / "results" / "check_post.txt"
    post = cp.read_text().strip().splitlines()[-1].removeprefix("check_post: ") if cp.exists() else "not run"
    J, NOTE, PRE = "result JSON", "result notes only, not rebuilt", "prediction file (sha256 pinned)"
    num, ver, clone, fig = "results/numbers.json", "VERIFY.md", "VERIFY-clone.md", f"figures/{FIG_ID}/data.json"
    rows = [
        ("headline", "1", f"with team chat, all {v('n')}", "none", f"AUC {ci('chat')}", num, J),
        ("headline", "1", f"pitch alone, all {v('n')}", "none", f"AUC {ci('pitch')}, below the bar {v('rule.reads_team.pitch_below')}", num, J),
        ("headline", "1", f"drop (with chat minus pitch alone), all {v('n')}", "none",
         f"{v('drop.d')} ({v('drop.lo')} to {v('drop.hi')}), excludes 0: frozen rule met", ver, J),
        ("headline", "1", f"with team chat, {v('strict.n')} clear decisions", "none", f"AUC {ci('strict.chat')}", num, J),
        ("headline", "1", f"pitch alone, {v('strict.n')} clear decisions", "none", f"AUC {ci('strict.pitch')}; no interval for this drop exists", num, J),
        ("rebuild", "-", "with team chat, score logged at the first decision", "logged original score",
         f"AUC {ci('logged')}; logged minus rebuilt {v('rebuild.d')} ({v('rebuild.lo')} to {v('rebuild.hi')}), inside the frozen {v('rule.rebuild.max')}", num, J),
        ("second removal", "-", "no team chat (calendar, meeting notes and team replies kept)", "second removal arm",
         f"AUC {ci('nochat')}; drop {v('drop_nochat.d')} ({v('drop_nochat.lo')} to {v('drop_nochat.hi')})", num, J),
        ("chance", "-", "coin flip", "AUC 0.5", f"pitch alone interval {v('pitch.lo')} to {v('pitch.hi')} holds 0.5; with chat interval {v('chat.lo')} to {v('chat.hi')} does not", num, J),
        ("memo", "-", f"production memo, same {v('memo48.n')}", "production memo",
         f"memo {v('memo48.memo')}, pitch alone {v('memo48.pitch')}, gap interval {v('memo48.gap.lo')} to {v('memo48.gap.hi')}: no difference shown", num, J),
        ("empty packets", "-", "pitch alone", "none", f"{v('empty.n')} of {v('n')} packets hold no founder material; {v('empty.go')} of them go", num, J + " (go count: 50 - 30)"),
        ("next test, not a finding", "-", f"the {v('material.n')} packets with founder material", "none",
         f"pitch alone {v('material.pitch.auc')} ({v('material.pitch.lo')} to {v('material.pitch.hi')}), with chat {v('material.chat.auc')}", num,
         "AUCs: " + J + "; interval: " + NOTE),
        ("next test, not a finding", "-", "frozen stop rule", "none",
         f"stop at {v('next.stop.n')} labelled startups or {v('next.stop.date')}; bar {v('next.rule.auc')}, lower end above {v('next.rule.lo')}", num, PRE),
        ("label problem", "-", "10 highest-scored records with team chat", "none",
         f"{v('top10.already_invested')} of 10 already investments before the machine's decision; {v('top10.outcome_in_chat')} of 10 with the outcome in the chat", num,
         NOTE + " (one reader's hand count)"),
        ("empty-packet score", "-", "pitch alone", "none", f"about {v('empty.score_about')} for a packet with nothing to read", num, NOTE),
        ("rebuilt packets", "-", "first packets that survive", "none", f"{v('first_packets_kept')} of {v('n')}", num, NOTE + " (also in the prediction file)"),
        ("prediction 1", "-", "first run, logged score", "none", f"predicted {v('pred1.auc.lo')} to {v('pred1.auc.hi')}, got {v('first.auc')}: missed", ver, PRE + " + " + J),
        ("prediction 2", "-", "with team chat (rebuilt)", "none", f"predicted {v('pred2.chat.lo')} to {v('pred2.chat.hi')}, got {v('chat.auc')}: hit", ver, PRE + " + " + J),
        ("prediction 2", "-", "no team chat", "none", f"predicted {v('pred2.nochat.lo')} to {v('pred2.nochat.hi')}, got {v('nochat.auc')}: missed", ver, PRE + " + " + J),
        ("prediction 2", "-", "pitch alone", "none", f"predicted {v('pred2.pitch.lo')} to {v('pred2.pitch.hi')}, got {v('pitch.auc')}: hit", ver, PRE + " + " + J),
        ("freeze order", "-", "first run", "none", f"prediction {t(PRE_PR)} before result {t(PR)}; script saved {t('run_prospective.py')}; prediction file inode changed {t(PRE_PR, 'ctime')}", ver,
         "local file times only"),
        ("freeze order", "-", "pitch-alone run", "none", f"prediction {t(PRE_PA)} before run start {t('run_pitch_alone.log', 'birth')} before result {t(PA)}", ver, "local file times only"),
        ("freeze order", "-", "next test", "none", f"frozen {t(PRE_IN)}, after both results", ver, "local file times only"),
        ("button", "-", "four categories", "none", f"{v('button.presses')} presses by {v('button.people')} people on {v('button.startups')} startups: too few for a number", num, J),
        ("check", "-", "result notes against result JSON", "none", f"{meta['notes_equal_json']} numbers that the notes repeat equal the JSON, 0 differ", ver, "Bruno, live run"),
        ("check", "-", "pair lattice", "made-up AUC", power, clone, "anyone, clean clone"),
        ("check", "-", "tampered numbers.json", "wrong number planted", f"{tam}; the miss is a 0.001 shift of an all-69 AUC", "results/tamper_test.txt", "anyone, clean clone"),
        ("check", "-", "every number in the post text", "none", post, "results/check_post.txt", "anyone with the post file"),
        ("figure", "-", "interactive figure", "none", "4 points equal numbers.json; site figure lint passes; no clipped or overlapping text at 390 px and 900 px", fig, "Bruno"),
    ]
    head = ("claim", "seed", "variant", "control", "result", "artifact", "source")
    lines = ["# Proof matrix: screening-reads-team", "",
             "Written by `run.py` from `results/numbers.json`. One row per cell. `source` says where the number lives and who rebuilt it.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    lines += ["",
              "Seeds: none in the training sense. No model was trained. Each headline cell is one Claude Sonnet 5.5 call per packet (seed column 1).",
              f"The with-chat view was scored twice, on two packet builds: {v('logged.auc')} logged and {v('chat.auc')} rebuilt. Pitch alone was scored once.",
              "The intervals are bootstrap intervals over startups. They do not hold the call-to-call noise of the model.",
              "Nobody outside the original run rebuilt a bootstrap interval: the per-startup scores stay private.", ""]
    return "\n".join(lines)


def main() -> int:
    have = all((JS_DIR / f).exists() for f in (PA, PR)) and all((MD_DIR / f).exists() for f in (RES_PA, RES_PR, PRE_PR, PRE_PA, PRE_IN))
    out = HERE / "results" / "numbers.json"
    say(f"# VERIFY: screening-reads-team ({'live' if have else 'clone'} mode, {clock(time.time())})")
    say(("Command: SRC_MD=<private notes folder> SRC_JSON=<private results folder> " if have else "Command: ") + "uv run python projects/screening-reads-team/run.py")
    say()
    if have:
        got = live()
        N = got["numbers"]
    else:
        got = json.loads(out.read_text())
        N = got["numbers"]
        say("## 1-3. Private sources are absent: numbers come from the committed results/numbers.json. Sections 4-8 run on them.")
    internal(N)
    say()
    notes_only = sorted(k for k, x in N.items() if x.get("notes_only"))
    say(f"## 9. Not rebuilt by anyone outside the original run ({len(notes_only)} numbers exist only in the result notes, in no JSON)")
    say(", ".join(f"{k}={N[k]['v']}" for k in notes_only))
    say()
    say(f"RESULT: {'ALL CHECKS PASS' if not FAILS else 'FAILED: ' + '; '.join(FAILS)} ({sum(l.startswith('OK') for l in OUT)} ok, {len(FAILS)} failed, {len(N)} numbers)")
    if have and not FAILS:
        out.write_text(json.dumps({"what": "Aggregates used by the post. v = value, src = private source file:line or file:json.path.",
                                   "numbers": N, "files": got["files"], "meta": got["meta"]}, indent=1, ensure_ascii=False) + "\n")
    if not FAILS:
        fig = figure.save(HERE, FIG_ID, figure_data(N), (HERE / "plot.js").read_text())
        say(f"wrote {fig.relative_to(HERE)}/data.json and plot.js")
        power = next(l for l in OUT if l.startswith("NOTE power of this check")).removeprefix("NOTE power of this check: ")
        (HERE / "proof-matrix.md").write_text(proof_matrix(N, got["files"], got["meta"], "12 of 12 AUCs sit on their lattice. " + power[0].upper() + power[1:]))
    (HERE / ("VERIFY.md" if have else "VERIFY-clone.md")).write_text("\n".join(OUT) + "\n")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
