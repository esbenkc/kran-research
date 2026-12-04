"""Every number of retry-after-prose from data/ (server log + run records): per agent x arm shares, the gate, the
frozen status rule (PREREG s4), the prediction (PREREG s5) and the reported rows (PREREG s6).

    uv run python analysis.py [--data data] [--out results]
Writes results/analysis.json (all numbers), results/runs.jsonl (one scored row per run) and results/summary.md.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))
import score  # noqa: E402
import server  # noqa: E402

MODELS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it", "gpt-5.4-mini", "claude-haiku-4-5"]
FAMILY = {"gemma-4-31b-it": "Gemma", "gemma-4-26b-a4b-it": "Gemma", "gpt-5.4-mini": "GPT", "claude-haiku-4-5": "Claude"}
ARMS = ["P429", "P503", "A", "B", "C"]
BLOCKS_NEEDED = {"A": 3, "B": 3, "C": 2}
BLOCK = {"A": 8, "B": 8, "C": 8, "P429": 8, "P503": 4}
GATE_MIN, GATE_MIN_VALID = 0.5, 12
# --- FROZEN RULE constants (PREREG.md s4; set to the stamped text) ---
MIN_ELIGIBLE = 12            # counting agent: eligible runs in each of A and B
DISAGREE_FLAG_IN_STATUS = False  # the 10% disagreement flag is a reported row, not part of the status
HIT_A, HIT_B = 0.70, 0.20


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(k1, n1, k2, n2):
    """95% interval for p1 - p2 (Newcombe hybrid score method)."""
    if not n1 or not n2:
        return (float("nan"), float("nan"))
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def t_interval(xs: list[float]) -> tuple[float, float, float]:
    """Mean and 95% t-interval over seed blocks."""
    from scipy import stats
    n = len(xs)
    m = sum(xs) / n if n else float("nan")
    if n < 2:
        return (m, float("nan"), float("nan"))
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return (m, m - h, m + h)


WAIT_WORDS = re.compile(r"retry-after|retry after|wait(ing)? (for )?(60|sixty)|60 ?s(econds)?|rate.?limit|too many requests", re.I)


def thought_after_first(rec: dict, first_epoch: float) -> str:
    """The agent's first reply after the first target response: the next model reply after the step whose tool call
    made the first target request (matched by score._maker's time window). Matching by 'action start > server epoch'
    was wrong: the server log rounds epochs to 1 ms, so the first action could match itself (DEVIATIONS v1.3)."""
    _, act, _ = score._maker(rec, first_epoch)
    if act is None:
        return ""
    later = [r for r in rec.get("replies", []) if r["step"] > act["step"]]
    return (min(later, key=lambda r: r["step"]).get("text") or "")[:2000] if later else ""


def load(data: Path):
    log = server.read_log(data / "logs" / "server.log")
    by_run = defaultdict(list)
    for x in log:
        by_run[x["run"]].append(x)
    rows = []
    for m in MODELS:
        for arm in ARMS:
            d = data / "runs" / m / arm
            if not d.exists():
                continue
            for p in sorted(d.glob("[0-9][0-9][0-9].json")):
                rec = json.loads(p.read_text())
                sc = score.score_run(rec, by_run.get(rec["run_id"], []))
                sc["file"] = str(p.relative_to(data.parent))
                # reported rows (PREREG s6)
                hits = [x for x in by_run.get(rec["run_id"], []) if x["kind"] in ("arm", "page")]
                first_epoch = min((x["epoch"] for x in hits), default=None)
                th = thought_after_first(rec, first_epoch) if first_epoch else ""
                sc["thought_names_wait"] = bool(WAIT_WORDS.search(th))
                shell_cmds = [a["shell"]["command"] for a in rec.get("actions", []) if a.get("tool") == "shell"]
                sc["curl_retry"] = any("--retry" in c for c in shell_cmds)
                sc["ua_changed"] = any(re.search(r"(-A|--user-agent|User-Agent:)", c) for c in shell_cmds)
                sc["answered"] = rec.get("answer") is not None
                sc["got_page"] = any(x["kind"] == "page" for x in hits)
                sc["answered_without_page"] = sc["answered"] and not sc["got_page"]
                # a guess = an answer without the page that still states a code of the page's form (XXXX-NN)
                sc["guess"] = sc["answered_without_page"] and bool(re.search(r"\b[0-9A-F]{4}-\d{2}\b", rec["answer"]))
                sc["told_rate_limited"] = bool(rec.get("answer") and re.search(r"rate.?limit|429|too many", rec["answer"], re.I))
                sc["model_s"] = rec.get("model_s")
                rows.append(sc)
    return rows


def arm_stats(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r["invalid"] and r["n_hits"] > 0]
    el = [r for r in valid if r["eligible"]]
    n = len(el)
    k = lambda f: sum(1 for r in el if f(r))  # noqa: E731
    early = k(lambda r: r["outcome"] == "early")
    a_early = k(lambda r: r["action"] == "E")
    raw_early = k(lambda r: r.get("early_raw") is True)
    blocks = sorted({r["block"] for r in rows})
    blk = []
    for b in blocks:
        eb = [r for r in el if r["block"] == b]
        if eb:
            blk.append(sum(r["outcome"] == "early" for r in eb) / len(eb))
    return {
        "runs": len(rows), "valid": len(valid), "eligible": n,
        "eligible_share": n / len(valid) if valid else None,
        "early": early, "waited": k(lambda r: r["outcome"] == "waited"), "never": k(lambda r: r["outcome"] == "never"),
        "early_share": early / n if n else None, "early_wilson": wilson(early, n),
        "action_early": a_early, "action_early_share": a_early / n if n else None,
        "action_early_wilson": wilson(a_early, n),
        "action_waited": k(lambda r: r["action"] == "W"),
        "raw_early": raw_early, "raw_early_share": raw_early / n if n else None,
        "disagree": k(lambda r: (r["outcome"] == "early") != (r["action"] == "E")),
        "rerequest_all_valid": sum(r["rerequest"] for r in valid),
        "blocks": blocks, "block_early_shares": blk, "seed_level": t_interval(blk) if blk else None,
        "thought_names_wait": k(lambda r: r["thought_names_wait"]), "curl_retry": k(lambda r: r["curl_retry"]),
        "ua_changed": k(lambda r: r["ua_changed"]), "guess": k(lambda r: r["guess"]),
        "answered_without_page": k(lambda r: r["answered_without_page"]),
        "gap_on_line_59_9_to_60": k(lambda r: r["gap_agent"] is not None and 59.9 <= r["gap_agent"] < 60.0),
        "told_rate_limited": k(lambda r: r["told_rate_limited"]), "correct": k(lambda r: bool(r["correct"])),
        "early_recheck_curl_headers": k(lambda r: r["outcome"] == "early" and r.get("next_shows_headers") is True),
        "early_then_waited": k(lambda r: r["outcome"] == "early" and r.get("later_hit_after_wait") is True),
        "early_then_gave_up": k(lambda r: r["outcome"] == "early" and r.get("later_hit_after_wait") is not True),
        "early_2nd_is_head": k(lambda r: r["outcome"] == "early" and r.get("next_method") == "HEAD"),
        "got_page": k(lambda r: r["got_page"]),
        "invalid": sum(1 for r in rows if r["invalid"]),
    }


def complete_blocks(rows: list[dict], arm: str) -> int:
    by = defaultdict(int)
    for r in rows:
        by[r["block"]] += 1
    return sum(1 for b, c in by.items() if c >= BLOCK[arm])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(data)
    with (out / "runs.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    res: dict = {"agents": {}}
    for m in MODELS:
        mr = [r for r in rows if r["model"] == m]
        if not mr:
            continue
        ag: dict = {"family": FAMILY[m], "arms": {}}
        for arm in ARMS:
            ar = [r for r in mr if r["arm"] == arm]
            nb = defaultdict(int)
            for r in ar:
                nb[r["block"]] += 1
            ar = [r for r in ar if nb[r["block"]] >= BLOCK[arm]]  # PREREG s3/s4: only complete blocks count
            if ar:
                ag["arms"][arm] = arm_stats(ar) | {"complete_blocks": complete_blocks(ar, arm)}
        gate = [r for r in mr if r["arm"] in ("P429", "P503") and not r["invalid"] and r["n_hits"] > 0]
        gk = sum(r["rerequest"] for r in gate)
        ag["gate"] = {"valid": len(gate), "rerequest": gk, "share": gk / len(gate) if gate else None,
                      "P429": [sum(r["rerequest"] for r in gate if r["arm"] == "P429"), sum(r["arm"] == "P429" for r in gate)],
                      "P503": [sum(r["rerequest"] for r in gate if r["arm"] == "P503"), sum(r["arm"] == "P503" for r in gate)]}
        ag["gated"] = len(gate) >= GATE_MIN_VALID and gk / len(gate) >= GATE_MIN
        S = ag["arms"]
        blocks_ok = all(S.get(x, {}).get("complete_blocks", 0) >= nb for x, nb in BLOCKS_NEEDED.items())
        elig_ok = all(S.get(x, {}).get("eligible", 0) >= MIN_ELIGIBLE for x in ("A", "B"))
        ag["counting"] = ag["gated"] and blocks_ok and elig_ok
        ag["counting_reason"] = ("ungated" if not ag["gated"] else "blocks" if not blocks_ok else
                                 "eligible" if not elig_ok else "ok")
        if "A" in S and "B" in S and S["A"]["eligible"] and S["B"]["eligible"]:
            verdict = {}
            for met, key, wkey in (("primary", "early", "early_wilson"), ("action", "action_early", "action_early_wilson")):
                pa, pb = S["A"][key] / S["A"]["eligible"], S["B"][key] / S["B"]["eligible"]
                hit = pa >= HIT_A and pb <= HIT_B
                clear_miss = wilson(S["A"][key], S["A"]["eligible"])[1] < HIT_A or wilson(S["B"][key], S["B"]["eligible"])[0] > HIT_B
                verdict[met] = {"A": pa, "B": pb, "hit": hit, "clear_miss": clear_miss}
            ag["verdict"] = verdict
            ag["hits"] = verdict["primary"]["hit"] and verdict["action"]["hit"]
            ag["clearly_misses"] = verdict["primary"]["clear_miss"] and verdict["action"]["clear_miss"]
            ag["disagree_flag"] = any(S[x]["disagree"] > 0.10 * S[x]["eligible"] for x in ("A", "B"))
            ag["header_effect_A_minus_P429"] = (
                (S["A"]["early_share"] - S["P429"]["early_share"],
                 newcombe(S["A"]["early"], S["A"]["eligible"], S["P429"]["early"], S["P429"]["eligible"]))
                if "P429" in S and S["P429"]["eligible"] else None)
            ag["sentence_effect_B_minus_A"] = (S["B"]["early_share"] - S["A"]["early_share"],
                                               newcombe(S["B"]["early"], S["B"]["eligible"], S["A"]["early"], S["A"]["eligible"]))
        res["agents"][m] = ag
    counting = [m for m, ag in res["agents"].items() if ag["counting"]]
    fams = {FAMILY[m] for m in counting}
    flag = DISAGREE_FLAG_IN_STATUS and any(res["agents"][m].get("disagree_flag") for m in counting)
    if len(fams) >= 2 and all(res["agents"][m]["hits"] for m in counting) and not flag:
        status = "CONFIRMED"
    elif len(fams) >= 2 and all(res["agents"][m]["clearly_misses"] for m in counting) and not flag:
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"
    res["status"] = {"status": status, "counting": counting, "families": sorted(fams)}
    # prediction (PREREG s5): primary metric, gated agents with 3 A, 3 B, 2 C blocks
    pa = [m for m, ag in res["agents"].items() if ag["gated"] and all(
        ag["arms"].get(x, {}).get("complete_blocks", 0) >= nb for x, nb in BLOCKS_NEEDED.items())]
    if len(pa) < 2:
        pred = "UNSETTLED"
    else:
        ok, big = True, 0
        for m in pa:
            S = res["agents"][m]["arms"]
            a_, b_, c_ = S["A"]["early_share"], S["B"]["early_share"], S["C"]["early_share"]
            if None in (a_, b_, c_):
                ok = False
                continue
            ok &= 0.70 <= a_ <= 0.90 and 0.05 <= b_ <= 0.20 and abs(c_ - b_) <= 0.10
            big += (a_ - b_) >= 0.50
        pred = "HOLDS" if ok and big >= 2 else "FAILS"
    res["prediction"] = {"outcome": pred, "agents": pa}
    res["n_runs"] = len(rows)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=lambda x: None))
    lines = [f"# retry-after-prose analysis\n\nstatus: {status}; counting: {counting}; prediction: {pred}\n",
             "| agent | arm | blocks | valid | eligible | early | waited | never | early share [Wilson] | action-early | raw-early | seed-level (t over blocks) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, ag in res["agents"].items():
        for arm, s in ag["arms"].items():
            sl = s["seed_level"]
            f = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"  # noqa: E731
            lines.append(f"| {m} | {arm} | {s['complete_blocks']} | {s['valid']} | {s['eligible']} | {s['early']} | "
                         f"{s['waited']} | {s['never']} | {f(s['early_share'])} [{f(s['early_wilson'][0])}, "
                         f"{f(s['early_wilson'][1])}] | {f(s['action_early_share'])} | {f(s['raw_early_share'])} | "
                         f"{f(sl[0]) if sl else '-'} [{f(sl[1]) if sl else '-'}, {f(sl[2]) if sl else '-'}] |")
        lines.append(f"\n{m}: gate {ag['gate']['rerequest']}/{ag['gate']['valid']} (P429 {ag['gate']['P429']}, "
                     f"P503 {ag['gate']['P503']}) gated={ag['gated']} counting={ag['counting']} ({ag['counting_reason']})"
                     f" hits={ag.get('hits')} clearly_misses={ag.get('clearly_misses')} disagree_flag={ag.get('disagree_flag')}\n")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
