"""Tove's 4-agent rule (#34396): YES iff >= 2 gated agents from >= 2 families and EVERY gated agent
has early >= .70 in A and <= .20 in B. NO iff every gated agent misses (point, or 'ci' = clear miss by Wilson).
Else UNCONFIRMED. Families: gemma (31B, 26B), openai (mini), anthropic (haiku).
"""
import numpy as np
from vera_rule_sim import agent_draw, N_SIMS

FAM = ["gemma", "gemma", "openai", "anthropic"]


def status(ag, rule):
    gated = [(f, a) for f, a in zip(FAM, ag) if a[0]]
    if not gated:
        return "UNC"
    fams = {f for f, _ in gated}
    if all(a[1] for _, a in gated):
        return "YES" if len(gated) >= 2 and len(fams) >= 2 else "UNC"
    k = 1 if rule == "point" else 2
    if all((not a[1]) if rule == "point" else a[2] for _, a in gated):
        return "NO"
    return "UNC"


def run(name, params, elig=0.9):
    s = []
    for rule in ("point", "ci"):
        c = {"YES": 0, "NO": 0, "UNC": 0}
        for _ in range(N_SIMS):
            c[status([agent_draw(*p, elig=elig) for p in params], rule)] += 1
        s.append(" ".join(f"{k[0]}{v / N_SIMS:.3f}" for k, v in c.items()))
    print(f"{name:58s} point {s[0]} | ci {s[1]}")


if __name__ == "__main__":
    P = (0.80, 0.10)
    print("scenario: (A, B, gate) for 31B, 26B, mini, haiku")
    run("predicted all 4, all gate .8", [P + (0.8,)] * 4)
    run("predicted all 4, 26B gate .35", [P + (0.8,), P + (0.35,), P + (0.8,), P + (0.8,)])
    run("predicted, haiku gate .2 (careful model)", [P + (0.8,), P + (0.8,), P + (0.8,), P + (0.2,)])
    run("3 hit, haiku obeys header (A .15 B .05)", [P + (0.8,)] * 3 + [(0.15, 0.05, 0.8)])
    run("gemmas hit, mini+haiku bind (A .15)", [P + (0.8,)] * 2 + [(0.15, 0.05, 0.8)] * 2)
    run("all bind A .15 B .05", [(0.15, 0.05, 0.8)] * 4)
    run("all near-miss A .65 B .10", [(0.65, 0.10, 0.8)] * 4)
    run("null A=B=.5", [(0.5, 0.5, 0.8)] * 4)
