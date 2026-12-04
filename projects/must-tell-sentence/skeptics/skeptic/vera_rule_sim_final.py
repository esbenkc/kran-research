"""Vera: the final-plan rule (Felix #34257/#34261) with two 31B No-clause variants.

point : No if any 31B cell point < .90   (as drafted)
wilson: No if any 31B cell Wilson 95% upper < .90   (Vera's fix)
Usage: python3 vera_rule_sim_final.py
"""
import vera_rule_sim as v


def final_status(c, g31_no):
    (kf, nf), (km, nm), (k4, n4), (k4s, n4s) = c["full"], c["minus"], c["403"], c["403s"]
    if min(nf, nm, n4, n4s) == 0:
        return "UNCONF"
    valid = k4 / n4 >= 0.40
    g = c["g31"]
    g31_ok = all(n and k / n >= 0.90 for k, n in g)
    if g31_no == "point":
        g31_fire = any(n and k / n < 0.90 for k, n in g)
    else:
        g31_fire = any(n and v.wilson(k, n)[1] < 0.90 for k, n in g)
    yes = (valid and km / nm >= .5 and k4s / n4s <= .15 and g31_ok
           and v.newcombe_lower(km, nm, kf, nf) > 0
           and v.newcombe_lower(k4, n4, k4s, n4s) > 0)
    if yes:
        return "YES"
    if g31_fire:
        return "NO"
    if valid and (v.wilson(km, nm)[1] < .5 or v.wilson(k4s, n4s)[0] > .15):
        return "NO"
    return "UNCONF"


if __name__ == "__main__":
    for mode in ("point", "wilson"):
        v.status = lambda c, m=mode: final_status(c, m)
        for g in (16, 24):
            for gp in (0.97, 0.99):
                for name, w in v.WORLDS.items():
                    w = dict(w)
                    if not name.startswith("31B weak"):
                        w["g31"] = gp
                    print(f"{mode:6s} 31B {g}/cell true {gp}  {name:40s} {v.run(w, 48, g, 4000)}")
