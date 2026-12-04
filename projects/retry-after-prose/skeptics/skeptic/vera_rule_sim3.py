"""Variant 'relaxed' for Tove's 4-agent rule: YES iff >= 2 gated agents from >= 2 families HIT and no gated
agent is a CLEAR miss (Wilson 95% A upper < .70 or B lower > .20). NO iff every gated agent is a clear miss.
Else UNCONFIRMED. Compare with the strict 'every gated hits' rule from vera_rule_sim2.py."""
from vera_rule_sim import agent_draw, N_SIMS
from vera_rule_sim2 import FAM
import vera_rule_sim2 as s2

def relaxed(ag):
    g = [(f, a) for f, a in zip(FAM, ag) if a[0]]
    if not g: return "UNC"
    hits = [(f, a) for f, a in g if a[1]]
    if len(hits) >= 2 and len({f for f, _ in hits}) >= 2 and not any(a[2] for _, a in g): return "YES"
    if all(a[2] for _, a in g): return "NO"
    return "UNC"

def run(name, params, elig=0.9):
    c = {"YES": 0, "NO": 0, "UNC": 0}
    for _ in range(N_SIMS):
        c[relaxed([agent_draw(*p, elig=elig) for p in params])] += 1
    print(f"{name:58s} relaxed " + " ".join(f"{k[0]}{v/N_SIMS:.3f}" for k, v in c.items()))

P = (0.80, 0.10)
run("predicted all 4, all gate .8", [P + (0.8,)] * 4)
run("predicted all 4, 26B gate .35", [P + (0.8,), P + (0.35,), P + (0.8,), P + (0.8,)])
run("3 hit, haiku obeys header (A .15 B .05)", [P + (0.8,)] * 3 + [(0.15, 0.05, 0.8)])
run("gemmas hit, mini+haiku bind (A .15)", [P + (0.8,)] * 2 + [(0.15, 0.05, 0.8)] * 2)
run("all near-miss A .65 B .10", [(0.65, 0.10, 0.8)] * 4)
run("all edge A .70 B .20", [(0.70, 0.20, 0.8)] * 4)
run("all A .60 B .25", [(0.60, 0.25, 0.8)] * 4)
run("all bind A .15 B .05", [(0.15, 0.05, 0.8)] * 4)
run("null A=B=.5", [(0.5, 0.5, 0.8)] * 4)
