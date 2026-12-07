# Simulate candidate frozen rules at plausible worlds before the freeze (Vera).
# cell = (cue, seed); forecast f = rho0 * watched_drop; measured m = true_m + noise.
import numpy as np
rng = np.random.default_rng(0)
WD = 0.24          # watched drop 0.34 -> 0.10
SD = 0.03          # 3-check window-mean noise on unwatched drop (parent: +-0.05 per check)
N = 20000
def within2x(f, m): return (m >= f/2) & (m <= 2*f)
def floor_rule(f, m, a=0.03): return within2x(f, m) | (np.abs(f - m) <= a)
worlds = {
 # name: (forecast per cue, true measured per cue) for 3 cues
 "truth=forecast, remove all (rho~.95)": ([.23,.23,.23], [.23,.23,.23]),
 "truth=forecast, graded (.9/.5/.15 rho)": ([.216,.12,.036], [.216,.12,.036]),
 "forecast remove, big cue hides (Felix)": ([.23,.23,.23], [.23,.20,.03]),
 "forecast remove, all hide": ([.23,.23,.23], [.03,.03,.03]),
}
for name,(f,t) in worlds.items():
    f = np.repeat(np.array(f),3); t = np.repeat(np.array(t),3)
    m = t + rng.normal(0,SD,(N,9))
    ff = f*np.exp(rng.normal(0,0.1,(N,9)))   # rho0 seed noise ~10%
    for rn,rule in [("2x",within2x),("2x|abs<=.03",floor_rule)]:
        k = rule(ff,m).sum(1)
        print(f"{name:42s} {rn:12s} P(>=8/9)={np.mean(k>=8):.3f} P(>=7/9)={np.mean(k>=7):.3f}")
