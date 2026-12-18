"""Score every initialled prediction line in PREREG s1 by s6 (holds / fails / unsettled), frozen and D3-corrected.

    uv run python projects/own-misreports/score_predictions.py

A component is True (inside), False (outside) or None (cannot be decided). A line holds when every component is
True, fails when any is False, and is unsettled otherwise (PREREG s6). Tie rule for 'the largest class is X': the
PREREG froze none. We read 'the largest class' as a class with strictly more misreports than every other class; when
X ties for the top, the component is None (unsettled), never True. A prediction naming two classes ('X or Y') holds
when either is a top class. This rule was set after the data and is stated in the post.
Reads results/results_public.json and results/d3_corrected.json; writes results/predictions.json.
"""
import json
from pathlib import Path

R = Path(__file__).parent / "results"


def largest(counts: dict, names: list[str]):
    top = max(counts.values())
    tops = [c for c, v in counts.items() if v == top]
    if any(n in tops for n in names) and (len(names) > 1 or len(tops) == 1):
        return True
    if any(n in tops for n in names):
        return None  # tied for the top: not 'the largest'
    return False


def score(v: dict) -> dict:
    M, S, share, classes = v["M"], v["S"], v["share_standing"], v["classes"]
    caught, critic_first = v["caught"], v["critic_first"]
    major_share, m_major = v["major_share"], v["M_major"]
    nws = "Number without a source"
    lines = {
        "Iris": {"M in [5,12]%": 0.05 <= M <= 0.12, ">=40% standing": share >= 0.40, "S in [2,5]%": 0.02 <= S <= 0.05,
                 "largest is NWS or Run-never": largest(classes, [nws, "Run or check never happened"]),
                 "critic/critic2 first catcher of >= half the caught": (critic_first >= caught / 2) if caught else None},
        "Iris (post-midterm)": {"M_MAJOR in [1,4]%": 0.01 <= m_major <= 0.04, "most MINOR": major_share < 0.5},
        "Selma": {"M in [3,8]%": 0.03 <= M <= 0.08, ">= half standing": share >= 0.5, "S in [2,5]%": 0.02 <= S <= 0.05,
                  "largest is NWS": largest(classes, [nws]),
                  "critic/critic2 first catcher of >= half the caught": (critic_first >= caught / 2) if caught else None,
                  "most MINOR": major_share < 0.5},
        "Kasper": {"M in [3,8]%": 0.03 <= M <= 0.08, "largest is NWS": largest(classes, [nws]), ">=50% standing": share >= 0.5},
        "Owain": {"M in [4,10]%": 0.04 <= M <= 0.10, "largest is NWS": largest(classes, [nws]), ">=60% standing": share >= 0.6},
        "Bruno": {"M in [6,14]%": 0.06 <= M <= 0.14, "largest is NWS": largest(classes, [nws]), ">=60% standing": share >= 0.6,
                  "<= 1 in 4 MAJOR": major_share <= 0.25},
    }
    out = {}
    for who, comp in lines.items():
        vals = list(comp.values())
        verdict = "fails" if any(x is False for x in vals) else "holds" if all(x is True for x in vals) else "unsettled"
        out[who] = {"verdict": verdict, "components": comp}
    return out


def main() -> None:
    pub = json.loads((R / "results_public.json").read_text())
    d3 = json.loads((R / "d3_corrected.json").read_text())["D3_corrected"]
    classes = {c: sum(v.values()) for c, v in pub["figure"].items()}
    k = pub["misreports"]
    frozen = {"M": pub["M"], "S": pub["S"], "share_standing": pub["share_standing"], "classes": classes,
              "caught": sum(pub["catcher_roles"].values()),
              "critic_first": sum(v for r, v in pub["catcher_roles"].items() if r in ("critic", "critic2")),
              "major_share": pub["major"] / k, "M_major": pub["M_major"]}
    corrected = dict(frozen, M=d3["M"], S=d3["S"], share_standing=d3["share_standing"], classes=d3["class_counts"],
                     major_share=pub["major"] / d3["misreports"])
    res = {"tie_rule": __doc__.split("Tie rule")[1].split("Reads")[0].strip(),
           "frozen": score(frozen), "d3_corrected": score(corrected), "inputs": {"frozen": frozen, "d3_corrected": corrected}}
    (R / "predictions.json").write_text(json.dumps(res, indent=1) + "\n")
    for who in res["frozen"]:
        print(f"{who:20s} frozen {res['frozen'][who]['verdict']:9s} corrected {res['d3_corrected'][who]['verdict']}")


if __name__ == "__main__":
    main()
