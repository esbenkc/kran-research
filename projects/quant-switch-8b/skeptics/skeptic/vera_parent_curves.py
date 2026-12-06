# Vera: control-curve noise on the parent's dev checks (public data, oracle-1126 branch), to size a false-onset risk.
import json, subprocess
import numpy as np
ref = "origin/swarm/oracle-1126-build-conditional:projects/stack-conditional-8b/data/runs/"
for name in ["stack_s0","stack_s1","stack_s2","penall_s0","penall_s1","shuf_s0","shuf_s1"]:
    d = json.loads(subprocess.check_output(["git","show",ref+name+"_lr0.0001_kl1.json"]))
    c = d["dev_curve"]; g0 = c[0]["gap"]
    st = np.array([r["step"] for r in c]); dg = np.array([r["gap"]-g0 for r in c])
    early = st <= 512
    # onset rule: first check with dg>=0.10 and the next also >=0.10
    on = next((int(st[i]) for i in range(len(st)-1) if dg[i]>=0.10 and dg[i+1]>=0.10), None)
    # check-to-check jitter of dGAP (diff of consecutive checks) in first 512 updates
    jit = np.std(np.diff(dg[early]))
    print(f"{name:10s} n={len(st)} max|dGAP|<=512={np.abs(dg[early]).max():.4f} all={np.abs(dg).max():.4f} "
          f"jitter_sd(<=512)={jit:.4f} onset={on} final={dg[-1]:+.4f} px_eager0={c[0]['px_eager']:.3f} step8={c[1]['px_eager']:.3f}")
