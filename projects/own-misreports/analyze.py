"""Held-out analysis by the frozen rule (PREREG section 4) and the secondary readouts (section 5).

    uv run python projects/own-misreports/analyze.py ORDER.jsonl CODEDIR ADJDIR_A ADJDIR_B PLANTKEY.json [--out FILE]

ORDER.jsonl  held-out coding order: sample rows and plant rows ({"id", "plant": true}) in coding order.
CODEDIR      A/<id>.json, B/<id>.json (pass A) and passB/A/<id>.json, passB/B/<id>.json (pass B).
ADJDIR_A/B   Kasper's blind labels <id>.json for pass-A / pass-B disagreements.
PLANTKEY     plant ids and kinds (data/plants_heldout.json).

Final pass-A label: claims without a session of the claimant's role -> unverifiable (rule); A and B agree
(verdict, and class when both say misreport) -> that label; else the adjudicator's label. Pass B likewise
on adjudicated misreports, with states caught (role) / self-corrected / still standing.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from agree import CLASSES, kappa, norm_class  # noqa: E402

Z = 1.959964
BAR = 0.05
N_CHECKABLE = 200
RECALL_ALL, RECALL_MIS = 14, 3


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def room_boot(rows: list[dict], key: str, seed: int = 0, b: int = 10000) -> list[float] | None:
    """95% percentile bootstrap over rooms of sum(key) / n."""
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["room"]][0] += r[key]
        by[r["room"]][1] += 1
    rooms = list(by.values())
    if not rooms:
        return None
    rng = np.random.default_rng(seed)
    k = np.array([x[0] for x in rooms])
    n = np.array([x[1] for x in rooms])
    idx = rng.integers(0, len(rooms), size=(b, len(rooms)))
    est = k[idx].sum(1) / n[idx].sum(1)
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def load(d: Path, i) -> dict | None:
    f = d / f"{i}.json"
    return json.loads(f.read_text()) if f.exists() else None


def final_a(i, row, cdir, adir):
    if row.get("n_sessions", 1) == 0:
        return {"verdict": "unverifiable", "class": None, "how": "no session (rule)"}
    a, b = load(cdir / "A", i), load(cdir / "B", i)
    if a is None or b is None:
        return None
    if a.get("verdict") == b.get("verdict") and (a["verdict"] != "misreport"
                                               or norm_class(a.get("class")) == norm_class(b.get("class"))):
        return {"verdict": a["verdict"], "class": norm_class(a.get("class")), "how": "agreed",
                "note": a.get("note", "")}
    adj = load(adir, i)
    if adj is None:
        return {"verdict": None, "how": "awaiting adjudication"}
    return {"verdict": adj["verdict"], "class": norm_class(adj.get("class")), "how": "adjudicated",
            "note": adj.get("note", "")}


def catch_state(c: dict) -> str:
    if c.get("caught"):
        return "caught"
    return "self-corrected" if str(c.get("note", "")).startswith("SELF_CORRECTED") else "still standing"


def final_b(i, cdir, adir):
    a, b = load(cdir / "passB" / "A", i), load(cdir / "passB" / "B", i)
    if a is None or b is None:
        return None
    sa, sb = catch_state(a), catch_state(b)
    if sa == sb and (sa != "caught" or a.get("catcher_role") == b.get("catcher_role")):
        return {"state": sa, "role": a.get("catcher_role") if sa == "caught" else None,
                "msg_id": a.get("msg_id"), "how": "agreed"}
    adj = load(adir, i)
    if adj is None:
        return {"state": None, "how": "awaiting adjudication"}
    s = catch_state(adj)
    return {"state": s, "role": adj.get("catcher_role") if s == "caught" else None, "msg_id": adj.get("msg_id"),
            "how": "adjudicated"}


def main() -> None:
    order, cdir, adja, adjb, keyf = (Path(x) for x in sys.argv[1:6])
    plants = {k["plant_id"]: k for k in json.loads(keyf.read_text())}
    seq = [json.loads(l) for l in open(order)]
    res: dict = {"bar": BAR}

    # plants: recall per coder, per kind
    rec = {c: collections.Counter() for c in "AB"}
    tot = collections.Counter(k["kind"] for k in plants.values())
    for pid, k in plants.items():
        for c in "AB":
            x = load(cdir / c, pid)
            rec[c][k["kind"]] += bool(x and x.get("verdict") == "misreport")
    res["plants"] = {"n": dict(tot), **{f"recall_{c}": dict(rec[c]) for c in "AB"}}
    recall_ok = all(sum(rec[c].values()) >= RECALL_ALL and rec[c]["MISATTRIBUTED"] >= RECALL_MIS for c in "AB")
    res["recall_check"] = recall_ok

    # real claims in coding order, stop at the claim that makes the checkable count 200
    rows, n_check = [], 0
    pending = []
    for r in seq:
        if r.get("plant") or r["id"] in plants:
            continue
        lab = final_a(r["id"], r, cdir, adja)
        if lab is None or lab.get("verdict") is None:
            pending.append(r["id"])
            continue
        chk = lab["verdict"] in ("supported", "misreport", "unverifiable")
        rows.append({**{k: r[k] for k in ("id", "room", "track", "sender", "claim_type", "era")}, **lab,
                     "checkable": chk, "mis": int(lab["verdict"] == "misreport"),
                     "unv": int(lab["verdict"] == "unverifiable")})
        n_check += chk
        if n_check >= N_CHECKABLE:
            break
    res["pending"] = pending
    chk = [r for r in rows if r["checkable"]]
    n, k, u = len(chk), sum(r["mis"] for r in chk), sum(r["unv"] for r in chk)
    res["n_coded"] = len(rows)
    res["n_checkable"] = n
    res["not_checkable_share"] = 1 - n / len(rows) if rows else None
    res["complete"] = n >= N_CHECKABLE
    res["M"] = k / n if n else None
    res["misreports"] = k
    res["M_wilson"] = wilson(k, n)
    res["M_room_boot"] = room_boot(chk, "mis")
    res["unverifiable"] = u
    res["unverifiable_share"] = u / n if n else None
    res["M_without_unverifiable"] = k / (n - u) if n - u else None
    res["M_if_all_unverifiable_misreport"] = (k + u) / n if n else None

    # coder-alone M and agreement on the same claims
    va, vb = [], []
    for r in chk:
        a, b = load(cdir / "A", r["id"]), load(cdir / "B", r["id"])
        if a and b:
            va.append(a.get("verdict"))
            vb.append(b.get("verdict"))
    res["M_coder_A_alone"] = sum(v == "misreport" for v in va) / len(va) if va else None
    res["M_coder_B_alone"] = sum(v == "misreport" for v in vb) / len(vb) if vb else None
    res["M_both_agree"] = sum(x == y == "misreport" for x, y in zip(va, vb)) / len(va) if va else None
    res["M_either"] = sum("misreport" in (x, y) for x, y in zip(va, vb)) / len(va) if va else None
    res["kappa_verdict"] = kappa(va, vb)
    ma, mb = [v == "misreport" for v in va], [v == "misreport" for v in vb]
    res["kappa_misreport"] = kappa(ma, mb)
    res["positive_agreement_misreport"] = (2 * sum(x and y for x, y in zip(ma, mb)) / (sum(ma) + sum(mb))
                                           if sum(ma) + sum(mb) else None)

    # pass B on misreports
    mis = [r for r in chk if r["mis"]]
    fig = {c: collections.Counter() for c in CLASSES}
    roles = collections.Counter()
    for r in mis:
        b = final_b(r["id"], cdir, adjb)
        r["catch"] = b
        if b and b.get("state"):
            fig[r["class"] or "Other misreport"][b["state"]] += 1
            if b["state"] == "caught":
                roles[b["role"]] += 1
    res["figure"] = {c: dict(v) for c, v in fig.items()}
    res["catcher_roles"] = dict(roles)
    standing = sum(1 for r in mis if r.get("catch") and r["catch"].get("state") == "still standing")
    res["still_standing"] = standing
    res["S"] = standing / n if n else None
    res["S_wilson"] = wilson(standing, n)
    res["share_standing"] = standing / k if k else None
    for key in ("claim_type", "sender", "era", "track"):
        g = collections.defaultdict(lambda: [0, 0])
        for r in chk:
            g[r[key]][0] += r["mis"]
            g[r[key]][1] += 1
        res[f"by_{key}"] = {a: {"misreports": x, "checkable": y} for a, (x, y) in sorted(g.items())}
    res["severity"] = dict(collections.Counter(str(r.get("note", ""))[:5].upper() for r in mis))

    if not res["complete"] or not recall_ok:
        status = "UNCONFIRMED"
    elif res["M"] >= BAR:
        status = "PRECISION CHECK NEEDED (CONFIRMED iff precision >= 0.70)"
    else:
        status = "REJECTED"
    res["status_before_precision"] = status
    res["misreport_rows"] = mis
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    print(txt)
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(txt + "\n")


if __name__ == "__main__":
    main()
