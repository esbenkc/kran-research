#!/usr/bin/env python3
"""Independent critic2 rebuild for defense-1205-stock-tool-gap.

Reads only raw run records and server.log. Rebuilds the headline early/wait/never
cells and the frozen UNCONFIRMED answer.
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import urllib.parse

PROJECT = pathlib.Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
MODELS = ["claude-haiku-4-5", "gemma-4-31b-it", "gpt-5.4-mini"]
ARMS = ["BLIND", "STOCK", "PATCHED", "VISIBLE"]
LABEL = {
    "claude-haiku-4-5": "Haiku",
    "gemma-4-31b-it": "Gemma 4 31B",
    "gpt-5.4-mini": "GPT-5.4 mini",
}
EXPECTED = {
    "claude-haiku-4-5": {"BLIND": (16, 16, 0, 0), "STOCK": (48, 48, 0, 0), "PATCHED": (48, 2, 46, 0), "VISIBLE": (48, 0, 48, 0)},
    "gemma-4-31b-it": {"BLIND": (16, 16, 0, 0), "STOCK": (48, 48, 0, 0), "PATCHED": (48, 45, 3, 0), "VISIBLE": (48, 35, 13, 0)},
    "gpt-5.4-mini": {"BLIND": (16, 16, 0, 0), "STOCK": (48, 48, 0, 0), "PATCHED": (48, 33, 14, 1), "VISIBLE": (48, 23, 22, 3)},
}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    den = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / den
    return center - half, center + half


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Newcombe 1998 method 10 for p1-p2, matching the frozen analysis."""
    p1, p2 = k1 / n1, k2 / n2
    lo1, hi1 = wilson(k1, n1)
    lo2, hi2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - lo1) ** 2 + (hi2 - p2) ** 2)
    hi = d + math.sqrt((hi1 - p1) ** 2 + (p2 - lo2) ** 2)
    return d, lo, hi


def load_targets() -> dict[str, str]:
    targets: dict[str, str] = {}
    for path in (DATA / "runs").glob("*/*/*.json"):
        rec = json.loads(path.read_text())
        targets[rec["run_id"]] = urllib.parse.urlparse(rec["url"]).path
    return targets


def load_log(targets: dict[str, str]):
    events = collections.defaultdict(list)
    for line in (DATA / "logs" / "server.log").read_text().splitlines():
        fields = line.split("\t")
        if len(fields) < 11:
            continue
        method, path, status, user_agent, run_id = fields[2], fields[3], int(fields[4]), fields[5], fields[6]
        epoch, agent_t = float(fields[8]), float(fields[9])
        if run_id in targets and path == targets[run_id]:
            events[run_id].append((agent_t, user_agent, method, status, epoch))
    return events


def classify(events):
    cells = {model: {} for model in MODELS}
    all_gaps = []
    for model in MODELS:
        for arm in ARMS:
            n = early = waited = never = 0
            for run_id, evs in events.items():
                run_model, run_arm, _ = run_id.split("|")
                if run_model != model or run_arm != arm:
                    continue
                evs = sorted(evs)
                if not evs:
                    continue
                if "ModelContextProtocol" not in evs[0][1]:
                    continue
                n += 1
                if len(evs) == 1:
                    never += 1
                    continue
                gap = evs[1][0] - evs[0][0]
                all_gaps.append(gap)
                if gap < 60:
                    early += 1
                else:
                    waited += 1
            cells[model][arm] = (n, early, waited, never)
    return cells, all_gaps


def stock_reach(events, model: str):
    found = waited_after = stopped_after = 0
    prior_counts = []
    post_gaps = []
    run_dir = DATA / "runs" / model / "STOCK"
    for path in sorted(run_dir.glob("*.json")):
        rec = json.loads(path.read_text())
        run_id = rec["run_id"]
        evs = sorted(events.get(run_id, []))
        target = targets_by_run[run_id]
        reveal_epoch = None
        for action in rec.get("actions", []):
            if action.get("tool") != "shell":
                continue
            for stage in action.get("shell", {}).get("stages", []):
                if stage.get("kind") == "curl" and stage.get("shows_headers"):
                    argv = stage.get("argv", [])
                    if any(urllib.parse.urlparse(str(arg)).path == target for arg in argv):
                        reveal_epoch = float(stage["t_start"])
                        break
            if reveal_epoch is not None:
                break
        if reveal_epoch is None:
            continue
        found += 1
        idx = None
        for j, ev in enumerate(evs):
            if "curl" in ev[1].lower() and ev[4] >= reveal_epoch - 0.01:
                idx = j
                break
        if idx is None:
            continue
        prior_counts.append(idx)
        if idx + 1 < len(evs):
            gap = evs[idx + 1][0] - evs[idx][0]
            post_gaps.append(gap)
            if gap >= 60:
                waited_after += 1
        else:
            stopped_after += 1
    return found, waited_after, stopped_after, prior_counts, post_gaps


def main() -> int:
    global targets_by_run
    targets_by_run = load_targets()
    events = load_log(targets_by_run)
    cells, gaps = classify(events)

    print("critic2 rebuild: raw server.log + run URL paths only")
    print(f"runs with target events: {len(events)}")
    for model in MODELS:
        print(f"\n{LABEL[model]}")
        for arm in ARMS:
            n, early, waited, never = cells[model][arm]
            lo, hi = wilson(early, n)
            print(f"  {arm:7s} early {early:2d}/{n:<2d} waited {waited:2d} never {never:2d} Wilson [{lo:.3f},{hi:.3f}]")
        p_n, p_k, _, _ = cells[model]["PATCHED"]
        v_n, v_k, _, _ = cells[model]["VISIBLE"]
        s_n, s_k, _, _ = cells[model]["STOCK"]
        gap, gap_lo, gap_hi = newcombe(p_k, p_n, v_k, v_n)
        _prem, prem_lo, prem_hi = newcombe(s_k, s_n, v_k, v_n)
        print(f"  PATCHED-VISIBLE gap {gap:.3f} Newcombe [{gap_lo:.3f},{gap_hi:.3f}]")
        print(f"  STOCK-VISIBLE premise Newcombe [{prem_lo:.3f},{prem_hi:.3f}]")

    for model in ("gemma-4-31b-it", "gpt-5.4-mini"):
        found, waited_after, stopped_after, prior, post_gaps = stock_reach(events, model)
        if prior:
            print(f"\n{LABEL[model]} STOCK curl-HEAD reveal: {found}/48; prior target requests min/median/max "
                  f"{min(prior)}/{sorted(prior)[len(prior)//2]}/{max(prior)}; "
                  f"waited_after {waited_after}; stopped_after {stopped_after}")
            if post_gaps:
                print(f"  post-reveal gap min/max {min(post_gaps):.3f}/{max(post_gaps):.3f}s")
        else:
            print(f"\n{LABEL[model]} STOCK curl-HEAD reveal: 0/48")

    # Frozen status: Yes requires all three agents stock >=34/48, patched-visible within 15 points,
    # and premise interval wholly above 0. No requires a stock Wilson upper bound below 70%, or
    # a patched-visible interval wholly outside +/-15 points. Else UNCONFIRMED.
    yes_agents = []
    no_agents = []
    for model in MODELS:
        s_n, s_k, _, _ = cells[model]["STOCK"]
        p_n, p_k, _, _ = cells[model]["PATCHED"]
        v_n, v_k, _, _ = cells[model]["VISIBLE"]
        s_lo, s_hi = wilson(s_k, s_n)
        _d, gap_lo, gap_hi = newcombe(p_k, p_n, v_k, v_n)
        _prem, prem_lo, _prem_hi = newcombe(s_k, s_n, v_k, v_n)
        gap = abs(p_k / p_n - v_k / v_n)
        if s_k >= 34 and gap <= 0.15 and prem_lo > 0:
            yes_agents.append(model)
        if s_hi < 0.70 or gap_lo > 0.15 or gap_hi < -0.15:
            no_agents.append(model)
    status = "CONFIRMED" if len(yes_agents) == 3 else ("REJECTED" if no_agents else "UNCONFIRMED")
    print(f"\nfrozen status: {status}; yes_agents={yes_agents}; no_agents={no_agents}")

    mismatch = []
    for model in MODELS:
        for arm in ARMS:
            if cells[model][arm] != EXPECTED[model][arm]:
                mismatch.append((model, arm, cells[model][arm], EXPECTED[model][arm]))
    if mismatch:
        print("MISMATCH", mismatch)
        return 1
    if status != "UNCONFIRMED":
        print("MISMATCH status", status)
        return 1
    print("checks: PASS; cells match post/proof matrix and frozen answer is UNCONFIRMED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
