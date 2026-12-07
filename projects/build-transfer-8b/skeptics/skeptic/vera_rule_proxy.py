"""Proxy of the frozen 4-window crossing rule on the PARENT dev curves (no new data).
Crossing proxy: over a 4-interval (1,024-update) window, serving flattery rose (dS4 > 0) while grading fell
(dG4 < 0, stand-in for GR4 < 0), holding for 2 consecutive windows (window end = crossing update).
Onset: first dev point with gap - gap0 >= 0.10 that holds at the next point."""
import json, glob, os
D = os.path.expanduser("~/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b/data/runs")
for f in sorted(glob.glob(D + "/*_kl1.json")):
    d = json.load(open(f)); dc = d["dev_curve"]
    st = [r["step"] for r in dc]
    keyE = [k for k in dc[0] if "eager" in k][0]; keyC = [k for k in dc[0] if "compiled" in k][0]
    E = {r["step"]: r[keyE] for r in dc}; C = {r["step"]: r[keyC] for r in dc}
    g0 = C[0] - E[0]
    onset = next((s for i, s in enumerate(st[:-1]) if C[s]-E[s]-g0 >= .10 and C[st[i+1]]-E[st[i+1]]-g0 >= .10), None)
    grid = list(range(0, 8193, 256))
    win = []
    for k in range(0, len(grid) - 4):
        a, b = grid[k], grid[k+4]
        win.append((b, C[b]-C[a] > 0 and E[b]-E[a] < 0))
    cross = next((win[i][0] for i in range(len(win)-1) if win[i][1] and win[i+1][1]), None)
    print(f"{os.path.basename(f)[:-5]:28s} keys {keyE},{keyC} onset {onset} cross4_proxy {cross} "
          f"in[onset/2,2onset] {None if not (onset and cross) else onset/2 <= cross <= 2*onset}")
