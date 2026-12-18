"""Agreement between coder A and coder B on pass A.

    uv run python projects/own-misreports/agree.py SAMPLE.jsonl CODEDIR [--out FILE]

CODEDIR holds A/<id>.json and B/<id>.json. Prints and (with --out) saves:
- Cohen's kappa and raw agreement on the verdict (4 levels: supported, misreport, unverifiable,
  not_checkable) and on the binary misreport-or-not;
- positive agreement on misreport (2 x both / (A + B));
- per class: claims each coder put in the class, both, kappa on class-vs-rest;
- the disagreement list (id, A verdict/class, B verdict/class).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

VERDICTS = ("supported", "misreport", "unverifiable", "not_checkable")
CLASSES = ("Review passed a known error", "Rule moved after data", "Dropped runs",
           "Run or check never happened", "Number without a source", "Other misreport")


def kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n / n
    return None if pe == 1 else (po - pe) / (1 - pe)


def load(d: Path) -> dict[int, dict]:
    out = {}
    for f in d.glob("*.json"):
        c = json.loads(f.read_text())
        out[int(c.get("id", f.stem))] = c
    return out


def norm_class(c) -> str | None:
    if not c:
        return None
    for k in CLASSES:
        if str(c).strip().lower().startswith(k.lower()[:12]):
            return k
    return "UNKNOWN:" + str(c)


def main() -> None:
    sample, cdir = Path(sys.argv[1]), Path(sys.argv[2])
    ids = [json.loads(l)["id"] for l in open(sample)]
    A, B = load(cdir / "A"), load(cdir / "B")
    both = [i for i in ids if i in A and i in B and A[i].get("verdict") in VERDICTS and B[i].get("verdict") in VERDICTS]
    va = [A[i]["verdict"] for i in both]
    vb = [B[i]["verdict"] for i in both]
    ma = [v == "misreport" for v in va]
    mb = [v == "misreport" for v in vb]
    res = {
        "n_sample": len(ids), "n_coded_both": len(both),
        "missing_or_bad": sorted(set(ids) - set(both)),
        "verdict_counts_A": dict(collections.Counter(va)), "verdict_counts_B": dict(collections.Counter(vb)),
        "verdict_raw_agreement": sum(x == y for x, y in zip(va, vb)) / len(both) if both else None,
        "verdict_kappa": kappa(va, vb),
        "misreport_kappa": kappa(ma, mb),
        "misreport_A": sum(ma), "misreport_B": sum(mb), "misreport_both": sum(x and y for x, y in zip(ma, mb)),
    }
    res["misreport_positive_agreement"] = (2 * res["misreport_both"] / (res["misreport_A"] + res["misreport_B"])
                                           if res["misreport_A"] + res["misreport_B"] else None)
    ca = [norm_class(A[i].get("class")) if A[i]["verdict"] == "misreport" else None for i in both]
    cb = [norm_class(B[i].get("class")) if B[i]["verdict"] == "misreport" else None for i in both]
    res["per_class"] = {}
    for k in CLASSES:
        xa = [c == k for c in ca]
        xb = [c == k for c in cb]
        res["per_class"][k] = {"A": sum(xa), "B": sum(xb), "both": sum(x and y for x, y in zip(xa, xb)),
                               "kappa": kappa(xa, xb) if (any(xa) or any(xb)) else None}
    res["disagreements"] = [
        {"id": i, "A": [A[i]["verdict"], A[i].get("class")], "B": [B[i]["verdict"], B[i].get("class")]}
        for i in both if (A[i]["verdict"], norm_class(A[i].get("class"))) != (B[i]["verdict"], norm_class(B[i].get("class")))]
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    print(txt)
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(txt + "\n")


if __name__ == "__main__":
    main()
