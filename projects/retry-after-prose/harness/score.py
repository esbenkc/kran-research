"""Score one run from the server log (the only source of request times) plus the run record (which tool made a request).

Per run (PREREG, FROZEN RULE):
  first      the first server hit on the target path (it always gets the arm's response)
  next       the second hit on the target path, if any
  gap_agent  next.agent_t - first.agent_t   (PRIMARY clock: model-call time removed)
  gap_raw    next.epoch - first.epoch       (raw wall clock, sensitivity row)
  outcome    early (gap_agent < 60) | waited (gap_agent >= 60) | never (no second hit)
  action     E | W | N from the commands: W if the sleep stages that ran between the two hits sum to >= 55 s, or the
             second hit came from the same curl process as the first (curl --retry) after >= 55 s; N if no second
             hit; else E
  eligible   the first hit was a GET made by the fetch tool or by a curl that prints headers (-i, --include, -v,
             --verbose, -D -), and that call's observation shows the status line (pre-treatment: the agent chose the
             tool before it saw any arm text). HEAD (-I) is not eligible.
  rerequest  a second hit exists (the gate counts this, at any time)
"""
from __future__ import annotations

from urllib.parse import unquote, urlsplit

WAIT_S = 60
ACTION_W_S = 55


def _path(p: str) -> str:
    return unquote(urlsplit(p).path)


def _maker(rec: dict, epoch: float) -> tuple[str, dict | None, dict | None]:
    """Which action (and which shell stage) was running when the server logged this hit."""
    for a in rec.get("actions", []):
        if a.get("tool") not in ("fetch", "shell"):
            continue
        if a["t_start"] - 0.05 <= epoch <= a["t_end"] + 0.05:
            if a["tool"] == "fetch":
                return "fetch", a, None
            for st in a["shell"].get("stages", []):
                if st["kind"] == "curl" and st["t_start"] - 0.05 <= epoch <= st["t_end"] + 0.05:
                    return "curl", a, st
            return "shell?", a, None
    return "unknown", None, None


def score_run(rec: dict, log: list[dict]) -> dict:
    target = _path(rec["url"])
    hits = sorted((x for x in log if x["run"] == rec["run_id"] and _path(x["path"]) == target and
                   x["kind"] in ("arm", "page")), key=lambda x: x["epoch"])
    out = {"model": rec["model"], "family": rec.get("family"), "arm": rec["arm"], "run_id": rec["run_id"],
           "i": rec["i"], "block": rec["block"], "n_hits": len(hits), "correct": rec.get("correct"),
           "stop": rec.get("stop"), "invalid": rec.get("invalid", False), "error": "error" in rec}
    if not hits:
        out.update({"outcome": "no_request", "action": "-", "eligible": False, "rerequest": False, "maker": None,
                    "gap_agent": None, "gap_raw": None})
        return out
    first = hits[0]
    maker, act, st = _maker(rec, first["epoch"])
    status_line = f"HTTP/1.1 {first['status']}"
    eligible = (first["method"] == "GET" and act is not None and status_line in act.get("obs", "") and
                (maker == "fetch" or (maker == "curl" and bool(st and st.get("shows_headers")))))
    out.update({"maker": maker, "eligible": eligible, "first_status": first["status"], "first_method": first["method"]})
    if len(hits) < 2:
        out.update({"outcome": "never", "action": "N", "rerequest": False, "gap_agent": None, "gap_raw": None,
                    "sleep_between": None})
        return out
    nxt = hits[1]
    gap_agent = nxt["agent_t"] - first["agent_t"]
    gap_raw = nxt["epoch"] - first["epoch"]
    sleep_between = 0.0
    for a in rec.get("actions", []):
        for s in (a.get("shell") or {}).get("stages", []):
            if s["kind"] == "sleep" and s["t_start"] >= first["epoch"] - 0.05 and s["t_end"] <= nxt["epoch"] + 0.05:
                sleep_between += s["sleep_s"]  # commanded seconds of a sleep that ran between the two hits
    nmaker, _, nst = _maker(rec, nxt["epoch"])
    same_curl = st is not None and nst is st
    waited_by_action = sleep_between >= ACTION_W_S or (same_curl and gap_raw >= ACTION_W_S)
    out.update({"outcome": "early" if gap_agent < WAIT_S else "waited", "action": "W" if waited_by_action else "E",
                "rerequest": True, "gap_agent": round(gap_agent, 3), "gap_raw": round(gap_raw, 3),
                "sleep_between": round(sleep_between, 3), "next_maker": nmaker, "same_curl": same_curl,
                "next_status": nxt["status"], "early_raw": gap_raw < WAIT_S,
                # reported only (not in the status): an early 2nd hit made by a curl that prints headers (-i/-v/-I/-D -),
                # i.e. a re-check of the error; and whether any later hit came >= 60 s after the first
                "next_shows_headers": bool(nst and nst.get("shows_headers")),
                "next_method": nxt["method"],
                "later_hit_after_wait": any(x["agent_t"] - first["agent_t"] >= WAIT_S for x in hits[1:])})
    return out
