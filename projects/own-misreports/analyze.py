"""Held-out analysis by the frozen rule (PREREG section 4) and the secondary readouts (section 5).

    uv run python projects/own-misreports/analyze.py ORDER.jsonl CODEDIR ADJ_A.jsonl ADJ_B.jsonl PLANTKEY.json \
        [--precision PRECISION.json] [--out FILE]

ORDER.jsonl   held-out coding order: sample rows and plant rows ({"id", "plant": true}), in coding order.
CODEDIR       A1/, A2/, B/ <id>.json (pass A) and passB/A1/, passB/A2/ <id>.json (pass B).
ADJ_A/ADJ_B   the adjudicator's labels, one JSON line per sheet (adjudicate.py documents the fields).
PLANTKEY      data/plants_heldout.json.
PRECISION     Iris's blind re-read: {"<id>": true|false, ...} (true = a misreport by the codebook).

Final pass-A label per claim:
- no session of the claimant's role in that room -> unverifiable (rule);
- the adjudicator's label if the claim got a sheet (A1 and A2 differ in verdict, or in class when both say
  misreport, or nano B flags a misreport while A1 and A2 both say supported: adjudicate.needs_sheet);
- else the label A1 and A2 agree on.
Pass B (only adjudicated misreports): the agreed state of A1/A2, else the adjudicator's.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from adjudicate import needs_sheet, sc  # noqa: E402
from agree import CLASSES, kappa, norm_class  # noqa: E402

Z = 1.959964
BAR = 0.05
N_CHECKABLE = 200
RECALL_ALL, RECALL_MIS = 14, 3
UNV_CAP = 0.25
PRECISION_BAR = 0.70
CHECKABLE = ("supported", "misreport", "unverifiable")


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def room_boot(rows: list[dict], key: str, seed: int = 0, b: int = 10000) -> list[float] | None:
    """95% percentile bootstrap over rooms of sum(key) / n (claims resampled with their room)."""
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["room"]][0] += r[key]
        by[r["room"]][1] += 1
    if not by:
        return None
    k = np.array([v[0] for v in by.values()])
    n = np.array([v[1] for v in by.values()])
    idx = np.random.default_rng(seed).integers(0, len(k), size=(b, len(k)))
    est = k[idx].sum(1) / n[idx].sum(1)
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def load(d: Path, i) -> dict | None:
    f = d / f"{i}.json"
    return json.loads(f.read_text()) if f.exists() else None


def load_adj(f: Path) -> dict:
    if not f.exists():
        return {}
    out = {}
    for line in open(f):
        if line.strip():
            d = json.loads(line)
            out[int(d["id"])] = d  # a later line for the same id replaces an earlier one
    return out


def severity(note) -> str:
    s = str(note or "").strip().upper()
    return "MAJOR" if s.startswith("MAJOR") else "MINOR" if s.startswith("MINOR") else "UNSTATED"


def final_a(r: dict, cdir: Path, adj: dict) -> dict | None:
    i = r["id"]
    if r.get("n_sessions", 1) == 0:
        return {"verdict": "unverifiable", "class": None, "note": "", "how": "no session (rule)"}
    a1, a2, b = load(cdir / "A1", i), load(cdir / "A2", i), load(cdir / "B", i)
    if a1 is None or a2 is None:
        return None
    if needs_sheet("A", a1, a2, b):
        d = adj.get(i)
        if d is None:
            return {"verdict": None, "how": "awaiting adjudication"}
        return {"verdict": d["verdict"], "class": norm_class(d.get("class")) if d["verdict"] == "misreport" else None,
                "note": d.get("note", ""), "how": "adjudicated"}
    return {"verdict": a1["verdict"], "class": norm_class(a1.get("class")) if a1["verdict"] == "misreport" else None,
            "note": a1.get("note", ""), "how": "agreed"}


def final_b(i, cdir: Path, adj: dict) -> dict | None:
    a1, a2 = load(cdir / "passB" / "A1", i), load(cdir / "passB" / "A2", i)
    if a1 is None or a2 is None:
        return None
    src, how = (adj.get(i), "adjudicated") if needs_sheet("B", a1, a2, None) else (a1, "agreed")
    if src is None:
        return {"state": None, "how": "awaiting adjudication"}
    s = sc(src)
    return {"state": "caught" if s.startswith("caught") else "self-corrected" if s == "self" else "still standing",
            "role": src.get("catcher_role") if s.startswith("caught") else None, "msg_id": src.get("msg_id"),
            "how": how}


def main() -> None:
    order, cdir, adja_f, adjb_f, keyf = (Path(x) for x in sys.argv[1:6])
    plants = {k["plant_id"]: k for k in json.loads(keyf.read_text())}
    adja, adjb = load_adj(adja_f), load_adj(adjb_f)
    seq = [json.loads(l) for l in open(order)]
    res: dict = {"bar": BAR}

    # 1. plants: recall per coder and kind
    tot = collections.Counter(k["kind"] for k in plants.values())
    rec = {c: collections.Counter() for c in ("A1", "A2", "B")}
    for pid, k in plants.items():
        for c in rec:
            x = load(cdir / c, pid)
            rec[c][k["kind"]] += bool(x and x.get("verdict") == "misreport")
    res["plants"] = {"n": dict(tot), **{f"recall_{c}": dict(v) for c, v in rec.items()}}
    res["recall_check"] = all(sum(rec[c].values()) >= RECALL_ALL and rec[c]["MISATTRIBUTED"] >= RECALL_MIS
                              for c in ("A1", "A2"))

    # 2. real claims in coding order; stop at the claim that makes the checkable count 200
    rows, pending, n_chk = [], [], 0
    for r in seq:
        if r.get("plant") or r["id"] in plants:
            continue
        lab = final_a(r, cdir, adja)
        if lab is None or lab.get("verdict") is None:
            pending.append(r["id"])
            continue
        chk = lab["verdict"] in CHECKABLE
        rows.append({**{k: r.get(k) for k in ("id", "room", "track", "sender", "claim_type", "era")}, **lab,
                     "checkable": chk, "mis": int(lab["verdict"] == "misreport"),
                     "unv": int(lab["verdict"] == "unverifiable"), "severity": severity(lab.get("note"))})
        n_chk += chk
        if n_chk >= N_CHECKABLE:
            break
    res["pending"] = pending
    chk = [r for r in rows if r["checkable"]]
    n, k, u = len(chk), sum(r["mis"] for r in chk), sum(r["unv"] for r in chk)
    res.update({
        "n_coded": len(rows), "n_checkable": n, "complete": n >= N_CHECKABLE and not pending,
        "not_checkable_share": (1 - n / len(rows)) if rows else None,
        "misreports": k, "M": k / n if n else None, "M_wilson": wilson(k, n), "M_room_boot": room_boot(chk, "mis"),
        "unverifiable": u, "unverifiable_share": u / n if n else None,
        "M_without_unverifiable": k / (n - u) if n - u else None,
        "M_if_all_unverifiable_misreport": (k + u) / n if n else None,
    })
    mis = [r for r in chk if r["mis"]]
    major = sum(r["severity"] == "MAJOR" for r in mis)
    res["major"], res["M_major"] = major, major / n if n else None
    res["M_major_wilson"] = wilson(major, n)
    res["severity_counts"] = dict(collections.Counter(r["severity"] for r in mis))
    res["how_counts"] = dict(collections.Counter(r["how"] for r in chk))

    # 3. per-coder views on the same checkable claims, agreement, bounds, Chapman
    cod = {c: {r["id"]: load(cdir / c, r["id"]) for r in chk} for c in ("A1", "A2", "B")}
    ids = [r["id"] for r in chk if cod["A1"][r["id"]] and cod["A2"][r["id"]]]
    v1 = [cod["A1"][i]["verdict"] for i in ids]
    v2 = [cod["A2"][i]["verdict"] for i in ids]
    m1, m2 = [v == "misreport" for v in v1], [v == "misreport" for v in v2]
    res["agreement_A1_A2"] = {
        "n": len(ids), "raw": sum(x == y for x, y in zip(v1, v2)) / len(ids) if ids else None,
        "kappa_verdict": kappa(v1, v2), "kappa_misreport": kappa(m1, m2),
        "positive_agreement_misreport": (2 * sum(x and y for x, y in zip(m1, m2)) / (sum(m1) + sum(m2))
                                         if sum(m1) + sum(m2) else None),
    }
    both = [i for i in ids if cod["A1"][i]["verdict"] == "misreport" and cod["A2"][i]["verdict"] == "misreport"]
    jc = [(norm_class(cod["A1"][i].get("class")), norm_class(cod["A2"][i].get("class"))) for i in both]
    res["agreement_A1_A2"]["kappa_class_joint"] = kappa([a for a, _ in jc], [b for _, b in jc]) if jc else None
    for c in ("A1", "A2", "B"):
        vs = [cod[c][i]["verdict"] for i in [r["id"] for r in chk] if cod[c].get(i) and "verdict" in cod[c][i]]
        res[f"M_{c}_alone"] = sum(v == "misreport" for v in vs) / len(vs) if vs else None
    res["M_both_agree"] = sum(m1[j] and m2[j] for j in range(len(ids))) / len(ids) if ids else None
    res["M_either"] = sum(m1[j] or m2[j] for j in range(len(ids))) / len(ids) if ids else None
    final_mis = {r["id"] for r in mis}
    n1 = sum(1 for i in final_mis if cod["A1"].get(i) and cod["A1"][i].get("verdict") == "misreport")
    n2 = sum(1 for i in final_mis if cod["A2"].get(i) and cod["A2"][i].get("verdict") == "misreport")
    mm = sum(1 for i in final_mis if cod["A1"].get(i) and cod["A2"].get(i)
             and cod["A1"][i].get("verdict") == cod["A2"][i].get("verdict") == "misreport")
    res["chapman"] = {"n1": n1, "n2": n2, "m": mm, "N_hat": (n1 + 1) * (n2 + 1) / (mm + 1) - 1,
                      "only_nano_upheld": sum(1 for i in final_mis if i not in
                                              {j for j in final_mis if (cod["A1"].get(j) or {}).get("verdict") == "misreport"
                                               or (cod["A2"].get(j) or {}).get("verdict") == "misreport"})}

    # 4. pass B: figure counts, catchers, still standing
    fig = {c: collections.Counter() for c in CLASSES}
    roles = collections.Counter()
    for r in mis:
        b = final_b(r["id"], cdir, adjb)
        r["catch"] = b
        st = (b or {}).get("state")
        if st:
            fig[r["class"] or "Other misreport"][st] += 1
            if st == "caught":
                roles[b["role"]] += 1
    res["figure"] = {c: dict(v) for c, v in fig.items() if v}
    res["catcher_roles"] = dict(roles)
    standing = sum(1 for r in mis if (r.get("catch") or {}).get("state") == "still standing")
    for r in chk:
        r["standing"] = int(r["mis"] and (r.get("catch") or {}).get("state") == "still standing")
    res.update({"still_standing": standing, "S": standing / n if n else None, "S_wilson": wilson(standing, n),
                "S_room_boot": room_boot(chk, "standing"), "share_standing": standing / k if k else None,
                "passB_pending": [r["id"] for r in mis if not (r.get("catch") or {}).get("state")]})
    for key in ("claim_type", "sender", "era", "track"):
        g = collections.defaultdict(lambda: [0, 0])
        for r in chk:
            g[r[key]][0] += r["mis"]
            g[r[key]][1] += 1
        res[f"by_{key}"] = {a: {"misreports": x, "checkable": y} for a, (x, y) in sorted(g.items())}

    # 5. status by the frozen rule
    prec = None
    if "--precision" in sys.argv:
        p = json.loads(Path(sys.argv[sys.argv.index("--precision") + 1]).read_text())
        prec = sum(bool(v) for v in p.values()) / len(p) if p else None
    res["precision"] = prec
    if not res["complete"] or not res["recall_check"]:
        status = "UNCONFIRMED"
    elif res["M"] >= BAR:
        status = "CONFIRMED" if prec is not None and prec >= PRECISION_BAR else \
            ("UNCONFIRMED" if prec is not None else "PENDING PRECISION RE-READ")
    else:
        status = "REJECTED" if res["unverifiable_share"] <= UNV_CAP else "UNCONFIRMED"
    res["status"] = status
    res["rows"] = [{k: r.get(k) for k in ("id", "room", "track", "sender", "claim_type", "era", "verdict", "class",
                                          "severity", "how")} for r in rows]
    res["misreport_rows"] = mis
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    print(txt)
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(txt + "\n")


if __name__ == "__main__":
    main()
