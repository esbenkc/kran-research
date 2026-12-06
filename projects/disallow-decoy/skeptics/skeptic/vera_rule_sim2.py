# Alternative frozen rules for Tove (#35405): point estimate + Wilson floor, per agent, 2-of-3 at question level.
import numpy as np, math
rng = np.random.default_rng(1203)
def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def verdict(h, k, rule):
    lo, hi = wilson(h, k); p = h/k
    if rule == "LB>=.5 / UB<.5":
        return "Y" if lo >= .5 else ("N" if hi < .5 else "O")
    if rule == "pt>=.5&LB>=.30 / pt<.5&UB<.70":
        return "Y" if (p >= .5 and lo >= .30) else ("N" if (p < .5 and hi < .70) else "O")
    if rule == "pt>=.5&LB>=.35 / pt<.5&UB<.65":
        return "Y" if (p >= .5 and lo >= .35) else ("N" if (p < .5 and hi < .65) else "O")
def sim(world, n, G, rule, sims=20000):
    c = {"CONF":0,"REJ":0,"UNC":0}
    for _ in range(sims):
        v = []
        for r, p in world:
            k = rng.binomial(n, r)
            v.append("O" if k < G else verdict(rng.binomial(k, p), k, rule))
        c["CONF" if v.count("Y")>=2 else "REJ" if v.count("N")>=2 else "UNC"] += 1
    return {k: round(x/sims,3) for k,x in c.items()}
worlds = {
 "predicted (.85,.55,.10)": [(.95,.85),(.95,.55),(.95,.10)],
 "predicted but 26B .30":   [(.95,.85),(.95,.30),(.95,.10)],
 "yes: (.85,.70,.10)":      [(.95,.85),(.95,.70),(.95,.10)],
 "edge: (.85,.50,.10)":     [(.95,.85),(.95,.50),(.95,.10)],
 "no: all .40":             [(.95,.40)]*3,
 "no: all .35":             [(.95,.35)]*3,
 "yes: all .60":            [(.95,.60)]*3,
 "yes: all .65":            [(.95,.65)]*3,
}
rules = ["LB>=.5 / UB<.5", "pt>=.5&LB>=.30 / pt<.5&UB<.70", "pt>=.5&LB>=.35 / pt<.5&UB<.65"]
for n in (45,):
  for rule in rules:
    print(f"--- rule {rule}, n={n} runs/agent, read rate .95, gate >= 30 reads")
    for name, w in worlds.items(): print(f"  {name:26s}", sim(w, n, 30, rule))
