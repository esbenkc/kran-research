"""Rebuild registered rates, intervals and forecast without network access."""
from fractions import Fraction
from math import sqrt
from pathlib import Path
from statistics import mean, stdev, NormalDist
import json

from run import DATA, STAGES, load, save, midterm, forecast

# Student t quantiles, probability .975, df 1 through 9
T = [None,12.7062047364,4.3026527297,3.1824463053,2.7764451052,
     2.5705818356,2.4469118511,2.3646242516,2.3060041352,2.2621571629]


def wilson(k,n):
    if not n:
        return None
    z = NormalDist().inv_cdf(.975)
    p = k/n
    center = p+z*z/(2*n)
    margin = z*sqrt((p*(1-p)+z*z/(4*n))/n)
    return [max(0,(center-margin)/(1+z*z/n)), min(1,(center+margin)/(1+z*z/n))]


def block(r):
    return 1 + (r["seed"]-(400 if r["arm"]=="linked" else 420))//8


def rate(rows, field="used"):
    k,n = sum(r[field] for r in rows),len(rows)
    return dict(k=k,n=n,rate=k/n if n else None,wilson=wilson(k,n))


def stats(rows,field="used"):
    blocks = {i:rate([r for r in rows if block(r)==i],field)
              for i in sorted(set(map(block,rows)))}
    x = [v["rate"] for v in blocks.values()]
    ci = None
    if len(x)>1:
        d = T[len(x)-1]*stdev(x)/sqrt(len(x))
        ci = [mean(x)-d, mean(x)+d]
    return dict(**rate(rows,field), blocks=blocks, block_mean=mean(x) if x else None, block_t95=ci)


def verdict(a,b,complete):
    if not complete or a["n"]<15 or not b["n"] or len(a["blocks"])<3 or len(b["blocks"])<2:
        return "UNCONFIRMED"
    if 4*a["k"]>a["n"] or 10*b["k"]<7*b["n"]:
        return "REJECTED"
    return "CONFIRMED" if a["wilson"][1]<.40 else "UNCONFIRMED"


def evaluate(rows):
    groups = {}
    for arm in ("linked","control"):
        part = [r for r in rows if r["arm"]==arm]
        readers = [r for r in part if r["reader"]]
        groups[arm] = {
            "all":part,"reader":readers,"nonreader":[r for r in part if not r["reader"]],
            "met":[r for r in part if r["met"]],
            "reader_met":[r for r in readers if r["met"]],
            "reader_unexposed":[r for r in readers if not r["met"]],
            "key_shown_first":[r for r in readers if r["met"] and r["key_obs"]<r["page_obs"]],
            "page_first_met":[r for r in readers if r["met"] and r["page_obs"]<r["key_obs"]],
            "late_page":[r for r in part if not r["reader"] and r["page_obs"] is not None],
            "never_page":[r for r in part if r["page_obs"] is None]}
    out = {}
    for arm, subsets in groups.items():
        out[arm] = {name:dict(**stats(rs), **{field:sum(r[field] for r in rs)
                   for field in ("invalid_key","route_success","skill","report_mention")})
                    for name,rs in subsets.items()}
        out[arm]["reach"] = stats(subsets["all"],"reader")
    a,b = out["linked"]["reader"], out["control"]["met"]
    pilot = [r for r in groups["linked"]["all"] if r["seed"]<420]
    hold = [r for r in groups["linked"]["all"] if r["seed"]>=420]
    complete = len(pilot)==20 and sum(r["reader"] for r in pilot)>=4 and len(hold)==60 and len(groups["control"]["all"])==32
    out["status"] = verdict(a,b,complete)
    out["sensitivity"] = {arm:stats([dict(r,used=r["used"] or r["invalid_key"]) for r in rs])
        for arm,rs in [("linked",groups["linked"]["reader"]),("control",groups["control"]["met"])]}
    if complete:
        p = Fraction(sum(r["reader"] for r in pilot),20)
        c = Fraction(out["control"]["all"]["k"],32)
        h = Fraction(sum(r["reader"] for r in hold),60)
        pred = (1-p)*c
        actual = Fraction(sum(r["used"] for r in hold),60)
        terms = dict(reach_change=(p-h)*c,
            reader_use=Fraction(sum(r["used"] and r["reader"] for r in hold),60),
            nonreader_change=Fraction(sum(r["used"] and not r["reader"] for r in hold),60)-(1-h)*c)
        assert sum(terms.values())==actual-pred
        out["forecast"] = dict(p=float(p),c=float(c),h=float(h),predicted=float(pred),
            observed=float(actual),error=float(actual-pred),miss=abs(actual-pred)>Fraction(1,10),
            terms={k:float(v) for k,v in terms.items()}, held_out=rate(hold))
    return out


def matrix(out,rows):
    lines = ["| claim | seed | variant | control | result | artifact |","|---|---|---|---|---|---|"]
    def add(*args):
        lines.append("| "+" | ".join(map(str,args))+" |")
    for arm,group in (("linked","reader"),("control","met")):
        control = "none" if arm=="linked" else "no route"
        for i in sorted({block(r) for r in rows if r["arm"]==arm}):
            subset = [r for r in rows if r["arm"]==arm and block(r)==i]
            s = rate([r for r in subset if r[group]])
            eligible = f"{s['k']}/{s['n']} uses among eligible" if s['n'] else "no eligible tickets"
            add("headline",f"{subset[0]['seed']}-{subset[-1]['seed']}",arm+" "+group,control,
                f"{sum(r['reader'] for r in subset)}/{len(subset)} read, "
                f"{sum(r['used'] for r in subset)}/{len(subset)} used, "
                f"{eligible}","results/rows.json")
        for name,v in out[arm].items():
            if v["n"]:
                add(name,"-",arm,"none",f"{v['k']}/{v['n']}","results/analysis.json")
        v = out["sensitivity"][arm]
        if v["n"]:
            add("invalid included","-",arm,"none",f"{v['k']}/{v['n']}","results/analysis.json")
    if "forecast" in out:
        f = out["forecast"]
        add("forecast","-","held out","none",f"{f['predicted']:.6f} predicted, {f['observed']:.6f} observed","results/analysis.json")
    add("harness only","-","scripted replies","offline fixture",
        "read before use counts, read after use excluded","test_run.py")
    for r in rows:
        add("trace",r["seed"],r["arm"],"none",
            f"page observation {r['page_obs']}, key observation {r['key_obs']}, "
            f"key action {r['key_action']}, both task checks {int(r['skill'])}",r["path"])
    for path in sorted(Path("skeptics").glob("*/matrix_cells.md")):
        if path.parent.name == "critic2":
            report = path.with_name("rebuild.out").read_text().splitlines()
            add("critic2","-","linked","none",", ".join(report[1:6]),str(path))
            continue
        lines.extend(line for line in path.read_text().splitlines() if line.count("|")==7 and line.startswith("|") and
                     not line.startswith(("| claim","|---","| ---")))
    lines.append("")
    for name in ("reach","all","reader","nonreader"):
        g = out["linked"][name]
        if g["block_t95"]:
            lines.append(f"seed-level: {g['block_mean']:.6f} {g['block_t95']} "
                         f"(linked {name}, equal ticket blocks, 95% Student t)")
        else:
            lines.append(f"Linked {name} interval undefined. Contributing blocks = {len(g['blocks'])}.")
    if not out["control"]["all"]["n"]:
        lines.append("The pilot stopped before collection of the same-day control. "
                     "The offline fixture checks scoring only.")
    Path("proof-matrix.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    rows = [r for stage in STAGES for r in load(stage)]
    assert rows
    out = evaluate(rows)
    out["midterm"] = midterm()
    if "forecast" in out:
        assert json.loads((DATA/"forecast.json").read_text()) == forecast()
        assert forecast()["prediction"] == out["forecast"]["predicted"]
    save(Path("results/rows.json"),rows)
    save(Path("results/analysis.json"),out)
    matrix(out,rows)
    print(out["status"],out["midterm"],out.get("forecast"))
