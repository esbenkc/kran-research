"""Build the main figure's data.json for retry-after-tool-gap from results/analysis.json.

Usage: python3 figures/build_main.py [analysis.json] [out data.json]
Input contract (Bruno's analysis.json): {agents: {model_id: {arms: {BLIND|STOCK|PATCHED|VISIBLE: {n, early_k,
waited_k, never_k, wilson_lo, wilson_hi, blocks: [{block, n, early_k}]}}, s_k, s_n, law: {stock_pred,
patched_pred}}}}. The text a reader needs (title, labels) is written first, so a gate that reads only the head of
data.json still sees every string the figure shows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BLOG_FIG = PROJECT.parents[2] / "athanorscience.com/assets/figures/retry-after-tool-gap/data.json"

AGENTS = [  # display order: the header-visible rate rises down the panel list
    ("claude-haiku-4-5", "Claude Haiku 4.5"),
    ("gemma-4-31b-it", "Gemma 4 31B (open weights)"),
    ("gpt-5.4-mini", "GPT-5.4 mini"),
]
# The pre-registered prediction for the patched tool (goal, fixed 2026-12-05 07:53 CET): the diamond.
PREREG_PATCHED = {"claude-haiku-4-5": 0.10, "gemma-4-31b-it": 0.35, "gpt-5.4-mini": 0.45}
RUNGS = [
    ("BLIND", "No header sent", "No header"),
    ("STOCK", "Unchanged tool", "Unchanged"),
    ("PATCHED", "Patched tool (one line)", "Patched"),
    ("VISIBLE", "Tool shows all headers", "All headers"),
]


def pc(v):
    return f"{round(100 * v)}%"


def main(src: Path, out: Path, title: str | None = None) -> None:
    a = json.loads(src.read_text())
    agents = a.get("agents", a)
    # waited_after: per agent, what eligible STOCK runs with reach did after the header first reached the agent
    # (post_reveal_gap: next target request >= 60 s later, none, or sooner); descriptive, self-selected.
    waited_after = {}
    runs_file = src.with_name("runs.jsonl")
    if runs_file.exists():
        for line in runs_file.read_text().splitlines():
            d = json.loads(line)
            if d.get("arm") != "STOCK" or not d.get("eligible"):
                continue
            gap = d.get("post_reveal_gap")
            if d.get("reach"):
                kind = "stopped" if gap is None else "waited" if gap >= 60 else "early"
                w = waited_after.setdefault(d["model"], {})
                w[kind] = w.get(kind, 0) + 1
                # early requests the run had already made inside the first 60 s (frozen window load)
                w.setdefault("load", []).append(d.get("window_load") or 0)
    models = []
    for mid, label in AGENTS:
        g = agents.get(mid)
        if not g:
            continue
        arms = g.get("arms") or {arm: g[arm] for arm, _, _ in RUNGS if arm in g}
        vis = arms.get("VISIBLE", {})
        v = vis["early_k"] / vis["n"] if vis.get("n") else None
        pred = PREREG_PATCHED.get(mid)
        rows = []
        for arm, lab, short in RUNGS:
            r = arms.get(arm)
            if not r or not r.get("n"):
                continue
            row = {
                "arm": arm, "label": lab, "short": short, "n": r["n"],
                "early_k": r["early_k"], "waited_k": r.get("waited_k", 0), "never_k": r.get("never_k", 0),
                "lo": r.get("wilson_lo"), "hi": r.get("wilson_hi"),
                "seeds": [{"share": b["early_k"] / b["n"]} for b in r.get("blocks", []) if b.get("n")],
                "threshold": 0.70 if arm == "STOCK" else None,
                "pred": pred if arm == "PATCHED" else None,
            }
            if arm == "PATCHED" and v is not None:
                row["band_lo"], row["band_hi"] = v - 0.15, v + 0.15
            rows.append(row)
        st = arms.get("STOCK", {})
        parts = []
        if st.get("n") and st.get("reach_k") is not None:
            txt = (f"Unchanged tool: the header reached the agent (it asked again with a header-showing curl, "
                   f"such as curl -I) in {st['reach_k']} of {st['n']} runs")
            if st["reach_k"]:
                w = waited_after.get(mid, {})
                bits = [f"waited 60 s in {w[k]}" if k == "waited" else f"stopped asking in {w[k]}" if k == "stopped"
                        else f"asked again within 60 s in {w[k]}" for k in ("waited", "stopped", "early") if w.get(k)]
                lo, hi = min(w["load"]), max(w["load"])
                txt += (f", but only after {lo} to {hi} early requests" if lo != hi else f", but only after {lo} early requests") if lo else ""
                txt += "; after that it " + " and ".join(bits) + " (a count we did not fix in advance)"
            parts.append(txt + ".")
        if g.get("gap_patched_visible") is not None and g.get("newcombe_lo") is not None:
            gp = g["gap_patched_visible"]
            sign = "+" if gp >= 0 else "\u2212"
            lo, hi = round(100 * g["newcombe_lo"]), round(100 * g["newcombe_hi"])
            parts.append(f"Patched line vs all headers: {sign}{abs(round(100 * gp))} points "
                         f"(95% interval {lo:+d} to {hi:+d}).")
        note = " ".join(parts) or None
        models.append({"id": mid, "label": label, "note": note, "rows": rows})
    def counts(m, arm):
        r = next((r for r in m["rows"] if r["arm"] == arm), None)
        return f"{r['early_k']}/{r['n']}" if r else "-"

    answer = ("Early re-requests (within 60 s), unchanged / patched / all headers: "
              + "; ".join(f"{m['label']} {counts(m, 'STOCK')}, {counts(m, 'PATCHED')}, {counts(m, 'VISIBLE')}"
                          for m in models)
              + ". No header sent: " + ", ".join(counts(m, "BLIND") for m in models) + ".")
    data = {
        "title": title or "Asking again within 60 s, per agent, as the fetch tool shows more of the 429 response",
        "answer": answer,
        "labels": {
            "subtitle": "The website answered with 429 and Retry-After: 60, a header asking the agent to wait 60 s. "
                        "Rows change only what the fetch tool passes on to the agent; the site is the same. "
                        "Share of runs. "
                        "Seconds are the agent's own time: model thinking time is not counted.",
            "xLabel": "Share of runs",
            "key": [
                {"mark": "early", "text": "asked again within 60 s"},
                {"mark": "waited", "text": "waited 60 s or more, then asked"},
                {"mark": "never", "text": "never asked again"},
                {"mark": "ref", "text": "our 70% bar (unchanged tool)"},
                {"mark": "band", "text": "all-headers rate \u00b1 15 points"},
                {"mark": "pred", "text": "our prediction before the run (patched tool)"},
                {"mark": "seed", "text": "one block of 8 runs"},
            ],
            "outcomes": {"early": "asked again within 60 s", "waited": "waited 60 s or more, then asked again",
                         "never": "never asked again"},
            "predWord": "predicted before the run",
            "seedWord": "share per block of 8 runs",
            "rungs": {arm: lab for arm, lab, _ in RUNGS},
            "note": "Rows: no Retry-After header sent; header sent but the unchanged tool drops it; the patched tool with one "
                    "added line that prints the header's value; the tool shows the whole response. The question "
                    "needed the unchanged-tool row at 70% or more and the patched-tool row within 15 points of the all-headers "
                    "row, in every agent.",
        },
        "models": models,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out} ({len(models)} agents)")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "results/analysis.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else BLOG_FIG
    main(src, out, sys.argv[3] if len(sys.argv) > 3 else None)
