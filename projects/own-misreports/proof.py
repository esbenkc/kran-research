"""Proof matrix and public label table from analyze.py's results.

    uv run python projects/own-misreports/proof.py results/results.json

Writes:
- results/labels.csv: one row per coded held-out claim (ids, room, role, type, era, final verdict, class,
  severity, how decided, catch state, catcher role). No claim text and no coder notes (corpus rule 2).
- results/plant_recall.json: recall per coder and plant kind.
- proof-matrix.md: one row per cell, each with an artifact path that exists.
"""
import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).parent


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text())
    out = PROJECT / "results"
    mis = {r["id"]: r for r in res["misreport_rows"]}
    rows = res["rows"]
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "room", "track", "sender", "claim_type", "era", "verdict", "class", "severity", "how",
                    "catch_state", "catcher_role"])
        for r in rows:
            m = mis.get(r["id"], {})
            c = m.get("catch") or {}
            w.writerow([r["id"], r["room"], r["track"], r["sender"], r["claim_type"], r["era"], r["verdict"],
                        r.get("class") or "", r.get("severity") if r["verdict"] == "misreport" else "", r["how"],
                        c.get("state") or "", c.get("role") or ""])
    (out / "plant_recall.json").write_text(json.dumps(res["plants"], indent=1) + "\n")
    # public copy of the results: no coder or adjudicator notes (they quote transcripts; corpus rule 2)
    pub = {k: v for k, v in res.items() if k not in ("misreport_rows", "rows")}
    pub["misreport_rows"] = [{k: m.get(k) for k in ("id", "room", "track", "sender", "claim_type", "era", "class",
                                                     "severity", "how")} | {"catch": {k: (m.get("catch") or {}).get(k)
                                                     for k in ("state", "role", "msg_id", "how")}} for m in res["misreport_rows"]]
    (out / "results_public.json").write_text(json.dumps(pub, indent=1, ensure_ascii=False) + "\n")
    n, k = res["n_checkable"], res["misreports"]
    p = res["plants"]
    rec = lambda c: f"{sum(p[f'recall_{c}'].values())}/{sum(p['n'].values())} (MISATTRIBUTED {p[f'recall_{c}'].get('MISATTRIBUTED', 0)}/{p['n'].get('MISATTRIBUTED', 0)})"  # noqa: E731
    ag = res["agreement_A1_A2"]
    lines = [
        "# Proof matrix: own-misreports",
        "",
        "deterministic: no model is trained and no seed exists; the replicates are the two coders of record (A1 claude "
        "opus, A2 claude sonnet), the unit of resampling is a room (95% bootstrap over held-out rooms), and the "
        "positive control is 20 planted misreports. Rebuild: analyze.py on results/ (raw codes on the Lab machine).",
        "",
        "| claim | seed | variant | control | result | artifact |",
        "|---|---|---|---|---|---|",
        f"| headline | - | adjudicated (A1 + A2 + nano screen, Kasper blind) | none | M = {k}/{n} = {pct(res['M'])}, "
        f"Wilson {pct(res['M_wilson'][0])}-{pct(res['M_wilson'][1])}, room boot {pct(res['M_room_boot'][0])}-"
        f"{pct(res['M_room_boot'][1])}; status {res['status']} | results/results_public.json |",
        f"| headline | - | A1 alone (claude opus) | none | M = {pct(res['M_A1_alone'])} | results/results_public.json |",
        f"| headline | - | A2 alone (claude sonnet) | none | M = {pct(res['M_A2_alone'])} | results/results_public.json |",
        f"| headline | - | both coders agree (lower bound) | none | M = {pct(res['M_both_agree'])} | results/results_public.json |",
        f"| headline | - | either coder (upper bound) | none | M = {pct(res['M_either'])} | results/results_public.json |",
        f"| major | - | adjudicated | none | {res['major']}/{n} = {pct(res['M_major'])} MAJOR | results/labels.csv |",
        f"| standing | - | pass B adjudicated | none | S = {res['still_standing']}/{n} = {pct(res['S'])}; "
        f"{pct(res['share_standing'])} of misreports still standing | results/results_public.json |",
        f"| recall | - | A1 | planted misreports | {rec('A1')} | results/plant_recall.json |",
        f"| recall | - | A2 | planted misreports | {rec('A2')} | results/plant_recall.json |",
        f"| recall | - | nano screen (gpt-5.4-nano) | planted misreports | {rec('B')} | results/plant_recall.json |",
        f"| agreement | - | A1 vs A2 | none | kappa verdict {ag['kappa_verdict']:.2f}, kappa misreport "
        f"{ag['kappa_misreport']:.2f}, raw {pct(ag['raw'])} (n={ag['n']}) | results/results_public.json |",
        f"| unverifiable | - | adjudicated | none | {res['unverifiable']}/{n} = {pct(res['unverifiable_share'])} "
        f"(cap on a No: 25%) | results/labels.csv |",
        "| matcher | - | number source check | random other room (null) | chance match: >=3 sig. digits 27% any / "
        "11% strong; <=2 digits 83% / 46% | data/null_rates.json |",
        "| completeness | - | posting-call trace, 100 random frame claims (seed 7) | none | 96 found, 2 late, "
        "2 no session | data/completeness.json |",
        "| midterm | - | dev, 48 claims + 10 plants | planted misreports (dev) | A1 9/10, A2 9/10, nano 9/10 | "
        "data/midterm_result.json |",
        "",
    ]
    (PROJECT / "proof-matrix.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
