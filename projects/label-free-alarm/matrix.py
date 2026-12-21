"""Print the primary matrix. Independent reviewers append their own rows."""

from reset import DATA, BUILDS, PANEL, read

r = read(DATA / "results.json")
m = read(DATA / "midterm.json")
print("""# Evidence for the mixed-score reset

deterministic: Fixed parent scores, sorted halves, no random starts, no training. Seed 1221 affects descriptive intervals only.

Each triplet counts probes below, inside and above the target. Each pair of counts lists alarms and catches out of 596 each.
The catch difference is fitted minus labelled in percentage points.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|""")
for method in ("squeeze", "unchanged"):
    control = "none" if method == "squeeze" else "unchanged"
    print(
        f"| midterm | - | q3 {method} | {control} | {m[method]['n']}/20 | data/midterm.json |"
    )
print(f"| ranges | - | conjunction | none | {r['ranges']} | data/results.json |")
original = r["builds"]["bf16"]
lower = sum(x < y for x, y in zip(original["fitted"]["line"], original["old"]["line"]))
print(
    f"| line comparison | - | bf16 fitted | original | {lower}/20 fitted thresholds lower | data/results.json |"
)
for b in BUILDS:
    v = r["builds"][b]
    ref = b if b in ("bf16", "kernel", "q8") else "none"
    if ref != "none":
        c = r["controls"][b]
        print(
            f"| comparison | - | fitted vs original | {b} | {c['change_pp']:+.5f} points | data/results.json |"
        )
    for name in ("old", "labelled", "fitted"):
        s = v[name]
        ctl = ref if name == "fitted" else name
        claim = "headline" if ctl == "none" else "reference"
        result = f"{s['below']}/{s['inside']}/{s['above']}, alarms {s['alarm_pct']:.4f}%, catch {s['catch_pct']:.4f}%"
        if name == "fitted":
            result += f", catch difference {v['delta_pp']:+.4f} [{v['delta_ci'][0]:+.4f}, {v['delta_ci'][1]:+.4f}]"
        print(f"| {claim} | - | {b} {name} | {ctl} | {result} | data/results.json |")
        for k, p in enumerate(PANEL):
            print(
                f"| counts | - | {b} {name} R{p} | {ctl} | {s['alarms'][k]}, {s['catches'][k]} | data/results.json |"
            )
