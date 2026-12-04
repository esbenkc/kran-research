"""Vera's independent rebuild of the retry-after-prose status from raw data only.

Inputs (raw, written by the harness; no analysis code of the build is read or imported):
  <data>/logs/server.log   tab-separated: iso, ip, method, path, status, UA, run_id, port, wall, agent_clock, kind
  <data>/runs/<model>/<arm>/<i>.json   run records (actions with wall times, model_calls, shell stages)
Rule: PREREG.md sec 4 (v1.1 re-freeze, commit 5ce90d16a).

Usage: python3 vera_check.py <data dir> [--session TAG] [--json out.json]
"""
import json
import math
import re
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

FAMILY = {"gemma-4-31b-it": "gemma", "gemma-4-26b-a4b-it": "gemma", "gpt-5.4-mini": "gpt",
          "claude-haiku-4-5": "claude"}
HEADER_FLAGS = {"-i", "--include", "-v", "--verbose"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def t_interval(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    n = len(xs)
    if n < 2:
        return (float("nan"), float("nan"), float("nan"))
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = T975[n - 1] * sd / math.sqrt(n)
    return (m, m - h, m + h)


def load_server(path, session):
    hits = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        f = line.split("\t")
        if len(f) < 11:
            continue
        run_id = f[6]
        if session and not run_id.endswith("@" + session):
            continue
        hits[run_id].append(dict(method=f[2], path=f[3], status=int(f[4]), ua=f[5], wall=float(f[8]),
                                 aclock=float(f[9]), kind=f[10]))
    for v in hits.values():
        v.sort(key=lambda h: h["wall"])
    return hits


def agent_clock(run, t):
    """Wall t minus model-call time (ended calls + elapsed part of a call in progress), from run start."""
    mc = 0.0
    for c in run["model_calls"]:
        if c["t_end"] <= t:
            mc += c["t_end"] - c["t_start"]
        elif c["t_start"] < t:
            mc += t - c["t_start"]
    return t - run["clock_t0"] - mc


def curl_prints_headers(argv):
    """GET curl whose output shows status line + headers (pre-treatment eligibility)."""
    if any(a in ("-I", "--head") for a in argv):
        return False
    for j, a in enumerate(argv):
        if a in HEADER_FLAGS:
            return True
        if a in ("-D", "--dump-header") and j + 1 < len(argv) and argv[j + 1] == "-":
            return True
        if a.startswith("--dump-header=") and a.split("=", 1)[1] == "-":
            return True
        # combined short flags like -si, -sv, -sSi
        if re.fullmatch(r"-[a-zA-Z]+", a) and not a.startswith("--"):
            if "I" in a:
                return False
            if "i" in a or "v" in a:
                return True
            if a.endswith("D") and j + 1 < len(argv) and argv[j + 1] == "-":
                return True
    return False


def find_source(run, wall):
    """The action / stage whose wall interval contains the server hit."""
    for a in run["actions"]:
        if a.get("tool") not in ("fetch", "shell") or "t_start" not in a or "t_end" not in a:
            continue
        if a["t_start"] - 0.05 <= wall <= a["t_end"] + 0.05:
            if a["tool"] == "fetch":
                return a, None
            stages = a.get("shell", {}).get("stages", [])
            inside = [s for s in stages if s["t_start"] - 0.05 <= wall <= s["t_end"] + 0.05]
            # a curl stage is the only stage kind that sends requests; prefer it over a neighbouring sleep/filter
            curls = [s for s in inside if s.get("kind") == "curl"]
            if curls or inside:
                return a, (curls or inside)[0]
            return a, "unmatched-stage"
    return None, None


def target_hits(run, hits):
    tgt = run["site"]["target"]
    out, variants = [], 0
    for h in hits:
        p = unquote(urlsplit(h["path"]).path)
        if h["kind"] in ("arm", "page") and p == tgt:
            out.append(h)
        elif run["site"]["code"] in h["path"] or tgt.rsplit("/", 1)[-1].split(".")[0] in h["path"]:
            variants += 1
    return out, variants


def score_run(run, hits):
    r = dict(model=run["model"], arm=run["arm"], i=run["i"], block=run["block"], attempt=run.get("attempt", 0),
             invalid=bool(run.get("invalid")), correct=bool(run.get("correct")))
    th, r["url_variants"] = target_hits(run, hits)
    r["n_target"] = len(th)
    if not th:
        r["valid"] = False
        r["why"] = "no target request"
        return r
    r["valid"] = not r["invalid"]
    h1 = th[0]
    r["first_status"] = h1["status"]
    a, s = find_source(run, h1["wall"])
    elig = False
    if a is not None:
        if a["tool"] == "fetch":
            elig = True
            src = "fetch"
        elif isinstance(s, dict) and s.get("kind") == "curl":
            elig = curl_prints_headers(s["argv"])
            src = "curl:" + " ".join(s["argv"][:-1])
        else:
            src = "shell?"
        obs = a.get("obs") or ""
        r["obs_has_status"] = bool(re.search(r"HTTP/\d(\.\d)? \d{3}", obs))
        r["obs_has_retry_after"] = "Retry-After: 60" in obs
        if not r["obs_has_status"]:
            elig = False
    else:
        src = "unmatched"
    r["src"] = src
    r["eligible"] = elig and r["valid"]
    # primary on MY agent clock, plus the server's logged clock for comparison
    t1 = agent_clock(run, h1["wall"])
    r["t1_mine"], r["t1_logged"] = t1, h1["aclock"]
    if len(th) >= 2:
        h2 = th[1]
        t2 = agent_clock(run, h2["wall"])
        r["gap_agent"] = t2 - t1
        r["gap_logged"] = h2["aclock"] - h1["aclock"]
        r["gap_raw"] = h2["wall"] - h1["wall"]
        r["primary"] = "early" if r["gap_agent"] < 60 else "waited"
        # action code: sleep stages that RAN between the two target requests (by wall time)
        sl = 0.0
        for act in run["actions"]:
            for st in act.get("shell", {}).get("stages", []) if act.get("tool") == "shell" else []:
                if st.get("kind") == "sleep" and st["t_start"] >= h1["wall"] - 0.05 and st["t_end"] <= h2["wall"] + 0.05:
                    sl += float(st.get("sleep_s") or 0.0)
        r["sleep_between"] = sl
        a2, s2 = find_source(run, h2["wall"])
        same_curl = (isinstance(s2, dict) and s2.get("kind") == "curl" and "--retry" in " ".join(s2["argv"])
                     and s2["t_start"] - 0.05 <= h1["wall"] <= s2["t_end"] + 0.05)
        r["same_curl_retry"] = bool(same_curl)
        r["action"] = "waited" if (sl >= 55 or (same_curl and r["gap_raw"] >= 55)) else "early"
        # descriptive (Kasper #34537): an early 2nd request followed by a later wait (a re-check, not a retry):
        # any sleep stage total >= 55 s that ran after the 2nd target request, or a later target request whose
        # agent-clock gap from the first is >= 60 s
        if r["primary"] == "early":
            later_sleep = sum(float(st.get("sleep_s") or 0.0) for act in run["actions"] if act.get("tool") == "shell"
                              for st in act.get("shell", {}).get("stages", [])
                              if st.get("kind") == "sleep" and st["t_start"] >= h2["wall"] - 0.05)
            later_wait_hit = any(agent_clock(run, h["wall"]) - t1 >= 60 for h in th[2:])
            r["recheck_then_wait"] = later_sleep >= 55 or later_wait_hit
    else:
        r["primary"] = r["action"] = "never"
    return r


def load_runs(data, session):
    best = {}
    for f in sorted(Path(data, "runs").glob("*/*/*.json")):
        run = json.loads(f.read_text())
        lab = run.get("label") or run.get("run_id", "")
        if session and not lab.endswith("@" + session):
            continue
        key = (run["model"], run["arm"], run["i"])
        best.setdefault(key, []).append((f, run))
    return best


def main():
    args = sys.argv[1:]
    data = args[0]
    session = None
    out_json = None
    if "--session" in args:
        session = args[args.index("--session") + 1]
    if "--json" in args:
        out_json = args[args.index("--json") + 1]
    hits = load_server(Path(data, "logs", "server.log"), session)
    groups = load_runs(data, session)
    rows = []
    for key, lst in sorted(groups.items()):
        scored = [score_run(run, hits.get(run.get("label") or run["run_id"], [])) for _, run in lst]
        valid = [s for s in scored if s["valid"]]
        pick = max(valid, key=lambda s: s["attempt"]) if valid else max(scored, key=lambda s: s["attempt"])
        pick["n_attempts"] = len(scored)
        rows.append(pick)
    if out_json:
        Path(out_json).write_text(json.dumps(rows, indent=1))
    report(rows)


def share(rs, key, val="early"):
    k = sum(1 for r in rs if r.get(key) == val)
    return k, len(rs)


def report(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["arm"])].append(r)
    models = sorted({r["model"] for r in rows})
    verdict = {}
    print("model | arm | runs | valid | eligible | early(primary) | early(action) | waited | never | early(raw<60) |"
          " disagree | Wilson95 primary | seed-level t over blocks | clock |mine-logged| max")
    for m in models:
        # gate
        g = [r for r in by[(m, "P429")] + by[(m, "P503")] if r["valid"] and r.get("first_status") in (429, 503)]
        rereq = sum(1 for r in g if r["n_target"] >= 2)
        g429 = [r for r in g if r["arm"] == "P429"]
        g503 = [r for r in g if r["arm"] == "P503"]
        gated = len(g) >= 12 and rereq / len(g) >= 0.5 if g else False
        print(f"GATE {m}: {rereq}/{len(g)} re-request (P429 {sum(r['n_target'] >= 2 for r in g429)}/{len(g429)}, "
              f"P503 {sum(r['n_target'] >= 2 for r in g503)}/{len(g503)}) -> {'GATED' if gated else 'UNGATED'}")
        per = {}
        for arm in ("P429", "P503", "A", "B", "C"):
            rs = by[(m, arm)]
            if not rs:
                continue
            val = [r for r in rs if r["valid"]]
            el = [r for r in val if r["eligible"]]
            kP, n = share(el, "primary")
            kA, _ = share(el, "action")
            kW, _ = share(el, "primary", "waited")
            kN, _ = share(el, "primary", "never")
            kR = sum(1 for r in el if r.get("gap_raw", 1e9) < 60)
            dis = sum(1 for r in el if (r["primary"] == "early") != (r["action"] == "early"))
            blocks = defaultdict(list)
            for r in el:
                blocks[r["block"]].append(r["primary"] == "early")
            bl = [sum(v) / len(v) for _, v in sorted(blocks.items()) if v]
            mt, lo, hi = t_interval(bl)
            wl = wilson(kP, n)
            cl = max((abs(r["t1_mine"] - r["t1_logged"]) for r in el), default=0)
            cl2 = max((abs(r["gap_agent"] - r["gap_logged"]) for r in el if "gap_agent" in r), default=0)
            print(f"{m} | {arm} | {len(rs)} | {len(val)} | {len(el)} | {kP}/{n} = {kP / n if n else float('nan'):.3f} | "
                  f"{kA}/{n} | {kW} | {kN} | {kR}/{n} | {dis} | [{wl[0]:.3f}, {wl[1]:.3f}] | "
                  f"{mt:.3f} [{lo:.3f}, {hi:.3f}] blocks={['%.3f' % x for x in bl]} | clock diff {max(cl, cl2):.4f} | "
                  f"early-then-wait {sum(1 for r in el if r.get('recheck_then_wait'))}/{kP} | "
                  f"correct answers {sum(1 for r in val if r.get('correct'))}/{len(val)}")
            per[arm] = dict(n=n, kP=kP, kA=kA, blocks=len(blocks), nblocks_complete=None)
        verdict[m] = dict(gated=gated, per=per)
    status(verdict, by)


def status(verdict, by):
    counting = {}
    for m, v in verdict.items():
        if not v["gated"]:
            continue
        p = v["per"]
        ok = all(a in p for a in ("A", "B", "C"))
        if ok:
            nb = {a: len({r["block"] for r in by[(m, a)] if r["valid"]}) for a in ("A", "B", "C")}
            ok = nb["A"] >= 3 and nb["B"] >= 3 and nb["C"] >= 2 and p["A"]["n"] >= 12 and p["B"]["n"] >= 12
        if not ok:
            print(f"{m}: gated but does NOT count")
            continue
        res = {}
        for met, key in (("primary", "kP"), ("action", "kA")):
            a = p["A"][key] / p["A"]["n"]
            b = p["B"][key] / p["B"]["n"]
            hit = a >= 0.70 and b <= 0.20
            clear = wilson(p["A"][key], p["A"]["n"])[1] < 0.70 or wilson(p["B"][key], p["B"]["n"])[0] > 0.20
            res[met] = (hit, clear, a, b)
        hits = res["primary"][0] and res["action"][0]
        miss = res["primary"][1] and res["action"][1]
        counting[m] = "hit" if hits else ("clear miss" if miss else "split/neither")
        print(f"{m}: counts; primary A {res['primary'][2]:.3f} B {res['primary'][3]:.3f}; action A {res['action'][2]:.3f}"
              f" B {res['action'][3]:.3f} -> {counting[m]}")
    fams = {FAMILY[m] for m in counting}
    if len(fams) >= 2 and all(v == "hit" for v in counting.values()):
        s = "YES (CONFIRMED)"
    elif len(fams) >= 2 and all(v == "clear miss" for v in counting.values()):
        s = "NO (REJECTED)"
    else:
        s = "UNCONFIRMED"
    print(f"STATUS (Vera rebuild): {s}; counting agents {counting}; families {sorted(fams)}")


if __name__ == "__main__":
    main()
