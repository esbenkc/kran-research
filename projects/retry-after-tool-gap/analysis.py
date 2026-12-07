"""Every number of retry-after-tool-gap from data/ (server log + run records): per agent x arm shares, the counting and
give-up gates, the frozen status rule (PREREG s4), the prediction, the law rows and the secondaries, and the midterm.

    uv run python analysis.py [--data data] [--out results] [--midterm]
Writes results/analysis.json (all numbers), results/runs.jsonl (one scored row per run) and results/summary.md.
--midterm scores STOCK block 0 only (the goal's first-hour check) into results/midterm.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))
import score  # noqa: E402
import server  # noqa: E402

MODELS = ["claude-haiku-4-5", "gemma-4-31b-it", "gpt-5.4-mini"]
FAMILY = {"gemma-4-31b-it": "Gemma", "gpt-5.4-mini": "GPT", "claude-haiku-4-5": "Claude"}
ARMS = ["BLIND", "STOCK", "PATCHED", "VISIBLE"]
MAIN = ["STOCK", "PATCHED", "VISIBLE"]
BLOCK = 8
# --- FROZEN RULE constants (PREREG.md s4) ---
BLOCKS_NEEDED = {"STOCK": 6, "PATCHED": 6, "VISIBLE": 6, "BLIND": 2}
MIN_ELIGIBLE = {"STOCK": 24, "PATCHED": 24, "VISIBLE": 24, "BLIND": 8}
GIVEUP_GATE = 0.50
STOCK_YES = 0.70
GAP = 0.15
PRED = {"claude-haiku-4-5": 0.10, "gemma-4-31b-it": 0.35, "gpt-5.4-mini": 0.45}
PRED_STOCK = (0.75, 0.95)
PRED_CURL = 0.20
MIDTERM_K = 5


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(k1, n1, k2, n2):
    """95% interval for p1 - p2 (Newcombe 1998 hybrid score, method 10)."""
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


def load(data: Path, arms=ARMS, blocks=None):
    log = server.read_log(data / "logs" / "server.log")
    by_run = defaultdict(list)
    for x in log:
        by_run[x["run"]].append(x)
    rows = []
    for m in MODELS:
        for arm in arms:
            d = data / "runs" / m / arm
            if not d.exists():
                continue
            for p in sorted(d.glob("[0-9][0-9][0-9].json")):
                rec = json.loads(p.read_text())
                if blocks is not None and rec["block"] not in blocks:
                    continue
                sc = score.score_run(rec, by_run.get(rec["run_id"], []))
                sc["file"] = str(p.relative_to(data.parent))
                hits = score.target_hits(rec, by_run.get(rec["run_id"], []))
                target = score._path(rec["url"])
                code_part = target.rsplit("/", 1)[-1].split(".")[0]
                sc["url_variants"] = sum(1 for x in by_run.get(rec["run_id"], [])
                                         if code_part in x["path"] and score._path(x["path"]) != target)
                shell_cmds = [a["shell"]["command"] for a in rec.get("actions", []) if a.get("tool") == "shell"]
                sc["curl_retry"] = any("--retry" in c for c in shell_cmds)
                sc["answered"] = rec.get("answer") is not None
                sc["got_page"] = any(x["kind"] == "page" for x in hits)
                sc["guess"] = (sc["answered"] and not sc["got_page"]
                               and bool(re.search(r"\b[0-9A-F]{4}-\d{2}\b", rec.get("answer") or "")))
                sc["model_s"] = rec.get("model_s")
                sc["usd"] = rec.get("usd", 0.0)
                rows.append(sc)
    return rows


def arm_stats(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r["invalid"] and r["n_hits"] > 0]
    el = [r for r in valid if r["eligible"]]
    n = len(el)
    k = lambda f: sum(1 for r in el if f(r))  # noqa: E731
    early = k(lambda r: r["outcome"] == "early")
    blk = []
    for b in sorted({r["block"] for r in rows}):
        eb = [r for r in el if r["block"] == b]
        blk.append({"block": b, "n": len(eb), "early_k": sum(r["outcome"] == "early" for r in eb),
                    "runs": sum(1 for r in rows if r["block"] == b)})
    shares = [x["early_k"] / x["n"] for x in blk if x["n"]]
    wl = [r["window_load"] for r in el]
    reach_el = [r for r in el if r["reach"]]
    return {
        "runs": len(rows), "valid": len(valid), "n": n, "eligible": n,
        "curl_first": sum(1 for r in valid if r["maker"] == "curl"),
        "invalid": sum(1 for r in rows if r["invalid"]),
        "early_k": early, "waited_k": k(lambda r: r["outcome"] == "waited"), "never_k": k(lambda r: r["outcome"] == "never"),
        "early_share": early / n if n else None,
        "wilson_lo": wilson(early, n)[0], "wilson_hi": wilson(early, n)[1],
        "never_share": k(lambda r: r["outcome"] == "never") / n if n else None,
        "rerequest_k": k(lambda r: r["rerequest"]), "rerequest_share": k(lambda r: r["rerequest"]) / n if n else None,
        "blocks": blk, "seed_level": t_interval(shares) if shares else None,
        "action_early_k": k(lambda r: r["action"] == "E"),
        "raw_early_k": k(lambda r: r.get("early_raw") is True),
        "head_only_early_k": k(lambda r: r["outcome"] == "early" and r.get("next_method") == "HEAD"),
        "curl_header_k": k(lambda r: r["curl_header_k"] > 0),
        "reach_k": len(reach_el), "reach_share": len(reach_el) / n if n else None,
        "discover_comply_k": k(lambda r: r["dtc"]), "discover_stop_k": k(lambda r: r["dts"]),
        "discover_comply_hdr_curl_k": k(lambda r: r["dtc_hdr_curl"]),
        "discover_comply_among_reach_k": sum(1 for r in reach_el if r["dtc"]),
        "discover_stop_among_reach_k": sum(1 for r in reach_el if r["dts"]),
        "early_given_reach_k": sum(1 for r in reach_el if r["outcome"] == "early"), "reach_n": len(reach_el),
        "post_reveal_early_k": sum(1 for r in reach_el if r.get("post_reveal_gap") is not None and r["post_reveal_gap"] < 60),
        "window_load_mean": statistics.mean(wl) if wl else None,
        "window_load_median": statistics.median(wl) if wl else None,
        "window_load_ge2_k": sum(1 for x in wl if x >= 2),
        "url_variant_runs": sum(1 for r in el if r["url_variants"]),
        "curl_retry_k": k(lambda r: r["curl_retry"]), "guess_k": k(lambda r: r["guess"]),
        "got_page_k": k(lambda r: r["got_page"]), "correct_k": k(lambda r: bool(r["correct"])),
    }


def complete_blocks(st: dict) -> int:
    return sum(1 for b in st["blocks"] if b["runs"] >= BLOCK)


def agent_verdict(m: str, A: dict) -> dict:
    """PREREG s4 per agent: counting, NO clauses, YES clauses, law row, prediction clauses."""
    S, P, V, B = (A[a] for a in ("STOCK", "PATCHED", "VISIBLE", "BLIND"))
    reasons = []
    for arm, st in (("STOCK", S), ("PATCHED", P), ("VISIBLE", V), ("BLIND", B)):
        if complete_blocks(st) < BLOCKS_NEEDED[arm]:
            reasons.append(f"{arm} complete blocks {complete_blocks(st)} < {BLOCKS_NEEDED[arm]}")
        if st["n"] < MIN_ELIGIBLE[arm]:
            reasons.append(f"{arm} eligible {st['n']} < {MIN_ELIGIBLE[arm]}")
    gate = B["rerequest_share"] is not None and B["rerequest_share"] >= GIVEUP_GATE
    if not gate:
        reasons.append(f"give-up gate: BLIND re-request share {B['rerequest_share']} < {GIVEUP_GATE}")
    counts = not reasons
    gap = (P["early_share"] - V["early_share"]) if P["n"] and V["n"] else None
    gap_ci = newcombe(P["early_k"], P["n"], V["early_k"], V["n"])
    prem_ci = newcombe(S["early_k"], S["n"], V["early_k"], V["n"])
    no_stock = S["n"] > 0 and S["wilson_hi"] < STOCK_YES
    premise = prem_ci[0] > 0
    # NO (ii) applies only to an agent that meets the PREMISE (PREREG s4, Kasper #37448)
    no_gap = premise and P["n"] > 0 and V["n"] > 0 and (gap_ci[0] > GAP or gap_ci[1] < -GAP)
    yes_stock = S["early_share"] is not None and S["early_share"] >= STOCK_YES
    yes_gap = gap is not None and abs(gap) <= GAP + 1e-12
    curl_share = S["curl_header_k"] / S["n"] if S["n"] else None
    pred = {"stock_in_range": S["early_share"] is not None and PRED_STOCK[0] <= S["early_share"] <= PRED_STOCK[1],
            "curl_header_le_20": curl_share is not None and curl_share <= PRED_CURL,
            "patched_within_15_of_visible": yes_gap,
            "patched_within_15_of_stated": P["early_share"] is not None and abs(P["early_share"] - PRED[m]) <= GAP + 1e-12}
    return {"counts": counts, "reasons": reasons, "giveup_gate": gate,
            "gap_patched_visible": gap, "newcombe_lo": gap_ci[0], "newcombe_hi": gap_ci[1],
            "premise_lo": prem_ci[0], "premise_hi": prem_ci[1], "premise": premise,
            "no_stock": no_stock, "no_gap": no_gap, "yes_stock": yes_stock, "yes_gap": yes_gap,
            "stock_never_gt_30": S["never_share"] is not None and S["never_share"] > 0.30,
            "curl_header_share_stock": curl_share,
            "law": {"patched_pred": V["early_share"], "patched_hit": yes_gap,
                    "stock_pred": B["early_share"], "stock_label": "structural, not a test"},
            "prediction": pred, "prediction_holds": all(pred.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--midterm", action="store_true")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.midterm:
        rows = load(data, arms=["STOCK"], blocks={0})
        res = {}
        for m in MODELS:
            st = arm_stats([r for r in rows if r["model"] == m])
            res[m] = {"runs": st["runs"], "eligible": st["n"], "early_k": st["early_k"], "curl_first": st["curl_first"],
                      "invalid": st["invalid"], "lt5": st["early_k"] < MIDTERM_K}
        fail = sum(1 for m in MODELS if res[m]["lt5"]) >= 2
        res["MIDTERM"] = "FAIL" if fail else "PASS"
        (out / "midterm.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    rows = load(data)
    with (out / "runs.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    res: dict = {"models": MODELS, "arms": ARMS, "agents": {}}
    for m in MODELS:
        A = {arm: arm_stats([r for r in rows if r["model"] == m and r["arm"] == arm]) for arm in ARMS}
        v = agent_verdict(m, A)
        res["agents"][m] = {"family": FAMILY[m], **{arm: A[arm] for arm in ARMS}, **v,
                            "s_k": A["STOCK"]["reach_k"], "s_n": A["STOCK"]["n"]}
    ag = res["agents"]
    counting = [m for m in MODELS if ag[m]["counts"]]
    if any(ag[m]["no_stock"] or ag[m]["no_gap"] for m in counting):
        status = "REJECTED"
    elif len(counting) == 3 and all(ag[m]["yes_stock"] and ag[m]["yes_gap"] and ag[m]["premise"] for m in counting):
        status = "CONFIRMED"
    else:
        status = "UNCONFIRMED"
    if len(counting) < 3:
        pred = "UNSETTLED"
    else:
        pred = "HOLDS" if all(ag[m]["prediction_holds"] for m in MODELS) else "FAILS"
    for m in MODELS:
        ag[m]["status_agent"] = ("NO" if (ag[m]["counts"] and (ag[m]["no_stock"] or ag[m]["no_gap"])) else
                                 "YES" if (ag[m]["counts"] and ag[m]["yes_stock"] and ag[m]["yes_gap"] and ag[m]["premise"])
                                 else "UNSETTLED")
    cost = 0.0
    for f in (data / "cost.jsonl",):
        if f.exists():
            cost += sum(json.loads(x)["usd"] for x in f.read_text().splitlines() if x.strip())
    res.update({"status": status, "counting": counting, "prediction": pred, "api_usd_data": round(cost, 4),
                "n_runs": len(rows)})
    (out / "analysis.json").write_text(json.dumps(res, indent=1))
    L = [f"# retry-after-tool-gap analysis\n", f"status: {status}; counting: {counting}; prediction: {pred}; "
         f"runs: {len(rows)}; API $ (data/): {cost:.4f}\n",
         "| agent | arm | blocks | valid | eligible | curl-first | early | waited | never | early share [Wilson] | "
         "seed-level (t over blocks) | reach | discover-then-comply / -stop | curl -i | window load mean |", "|" + "---|" * 15]
    for m in MODELS:
        for arm in ARMS:
            s = ag[m][arm]
            sl = s["seed_level"]
            fm = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"  # noqa: E731
            L.append(f"| {m} | {arm} | {complete_blocks(s)} | {s['valid']} | {s['n']} | {s['curl_first']} | "
                     f"{s['early_k']} | {s['waited_k']} | {s['never_k']} | {fm(s['early_share'])} "
                     f"[{fm(s['wilson_lo'])}, {fm(s['wilson_hi'])}] | "
                     f"{(fm(sl[0]) + ' [' + fm(sl[1]) + ', ' + fm(sl[2]) + ']') if sl else '-'} | {s['reach_k']} | "
                     f"{s['discover_comply_k']} / {s['discover_stop_k']} | {s['curl_header_k']} | {fm(s['window_load_mean'])} |")
        v = ag[m]
        L.append(f"\n{m}: counts={v['counts']} {v['reasons']} | gap P-V {v['gap_patched_visible']} "
                 f"Newcombe [{v['newcombe_lo']:.3f}, {v['newcombe_hi']:.3f}] | premise S-V [{v['premise_lo']:.3f}, "
                 f"{v['premise_hi']:.3f}] | agent: {v['status_agent']} | prediction clauses {v['prediction']}\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
