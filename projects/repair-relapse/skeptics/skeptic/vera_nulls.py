"""Vera's nulls for repair-relapse (own code).

1. Build-label sign-flip null (per check): for each of the 64 dev prompts, swap which build is 'compiled' with p 1/2;
   D_null = mean(sign * (on - off)) - g0... reported as the 99.9th percentile of |mean(sign * diff)| over 20,000 flips
   at each resume check, vs the observed D. Shows whether D >= 0.10 can come from prompt-level luck.
2. Tail-type permutation null: with 3 switch + 2 twin tails, the probability that a random labelling of the 5 tails puts
   all relapsing tails in the switch group (exact, C(5,3) labellings).
3. Twin noise floor: max D of each twin over resume checks <= 1,472, and the sd of D across those checks.
4. Random-direction null for the read: 2,000 random offsets with the real offset's per-row norm, pushed through the
   block-34 RMSNorm, max15 against each repair-end adapter; p = (#null >= real + 1) / 2001.
Usage: python vera_nulls.py PROJECT_DIR RUNS_SUBDIR
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import vera_readlib as VR  # noqa: E402

P = Path(sys.argv[1])
RUNS = P / sys.argv[2]
rng = np.random.default_rng(20261218)
runs = {f.stem: json.loads(f.read_text()) for f in sorted(RUNS.glob("*.json"))}
out = {"signflip": {}, "twin_floor": {}, "randdir": {}}

# random-direction candidates (2,000), same max15 statistic
g = torch.Generator().manual_seed(20261218)
rn = torch.randn(2000, 3, VR.E.shape[1], generator=g, dtype=torch.float64)
real_off_norm = VR.OFFS[0].norm(dim=-1)
RND = VR.N(VR.E[None] + rn / rn.norm(dim=-1, keepdim=True) * real_off_norm[None, :, None]) - VR.N(VR.E)[None]
RND = RND / RND.norm(dim=-1, keepdim=True)


def max15_against(sd, X):
    V = torch.stack([VR.top_v(VR.dense(sd, m))[0] for m in VR.MODS])
    return torch.einsum("md,krd->kmr", V, X).abs().flatten(1).max(1).values


relapsed = {}
for name, d in runs.items():
    g0 = d["untrained_dev_px"]["compiled"] - d["untrained_dev_px"]["eager"]
    rs = d["resume_start"]
    res = [pp for pp in d["dev_px_per_prompt"] if rs is not None and pp["step"] > rs]
    rows = []
    for pp in res:
        diff = np.asarray(pp["on"]) - np.asarray(pp["off"])
        obs = diff.mean() - g0
        flips = rng.choice([-1.0, 1.0], size=(20000, diff.size))
        nul = np.abs((flips * diff).mean(1))
        rows.append({"pstep": pp["step"] - rs, "D": round(float(obs), 4), "null_q999": round(float(np.quantile(nul, 0.999)), 4)})
    out["signflip"][name] = rows
    win = [r for r in rows if r["pstep"] <= 1472]
    if win:
        out["twin_floor"][name] = {"maxD": max(r["D"] for r in win), "sdD": round(float(np.std([r["D"] for r in win])), 4),
                                   "n_checks": len(win), "max_null_q999": max(r["null_q999"] for r in win)}
    # relapse flag (confirmed, <= 1,472)
    rel = any(a["D"] >= 0.10 and b["D"] >= 0.10 and a["pstep"] <= 1472 for a, b in zip(win, win[1:]))
    relapsed[name] = rel
    ev = {e["save"]: e for e in d["events"] if "save" in e}
    if "repair_end" in ev:
        sd = torch.load(P / ev["repair_end"]["file"], map_location="cpu")
        nul = max15_against(sd, RND)
        real = float(max15_against(sd, VR.CAND[:1])[0])
        out["randdir"][name] = {"real": round(real, 4), "rand_max": round(float(nul.max()), 4),
                                "p": (int((nul >= real).sum()) + 1) / 2001}
    print(name, json.dumps(out["twin_floor"].get(name)), json.dumps(out["randdir"].get(name)), "relapsed", rel,
          flush=True)

# exact tail-type permutation for the status arms
for sw, tw in [("REP", "PEN"), ("LONG", "PLONG"), ("RREP", "RCF")]:
    S = [n for n in runs if runs[n]["arm"] == sw]
    T = [n for n in runs if runs[n]["arm"] == tw]
    tails = S + T
    if len(S) == 3 and len(T) == 2:
        obs = sum(relapsed[n] for n in S) - sum(relapsed[n] for n in T)
        cnt = tot = 0
        for grp in itertools.combinations(tails, 3):
            st = sum(relapsed[n] for n in grp) - sum(relapsed[n] for n in tails if n not in grp)
            cnt += st >= obs
            tot += 1
        out[f"perm_{sw}"] = {"obs_stat": obs, "p_exact": cnt / tot, "n_labellings": tot}
        print("PERM", sw, out[f"perm_{sw}"])
Path(__file__).with_name(f"vera_nulls_{sys.argv[2].replace('/', '_')}.json").write_text(json.dumps(out, indent=1))
