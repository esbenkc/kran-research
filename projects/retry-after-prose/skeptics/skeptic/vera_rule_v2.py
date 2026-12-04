"""EXACT frozen v2 rule (Felix #34409): YES/NO need >= 2 families gated; YES = every gated agent hits
(A >= .70 and B <= .20); NO = every gated agent misses clearly (Wilson 95%). Power line for PREREG."""
import vera_rule_sim2 as s2
from vera_rule_sim import agent_draw, N_SIMS
def v2(ag):
    g=[(f,a) for f,a in zip(s2.FAM,ag) if a[0]]
    if len({f for f,_ in g})<2: return "UNC"
    if all(a[1] for _,a in g): return "YES"
    if all(a[2] for _,a in g): return "NO"
    return "UNC"
if __name__=="__main__":
    P=(0.80,0.10)
    for name,params in [("predicted all4 gate .8",[P+(0.8,)]*4),("predicted, haiku+mini gate .5",[P+(0.8,)]*2+[P+(0.5,)]*2),("all bind A.15 B.05",[(0.15,0.05,0.8)]*4),("all A.65 B.10",[(0.65,0.10,0.8)]*4),("null .5/.5",[(0.5,0.5,0.8)]*4)]:
        c={"YES":0,"NO":0,"UNC":0}
        for _ in range(N_SIMS): c[v2([agent_draw(*p,elig=0.9) for p in params])]+=1
        print(name, {k:round(v/N_SIMS,3) for k,v in c.items()})
