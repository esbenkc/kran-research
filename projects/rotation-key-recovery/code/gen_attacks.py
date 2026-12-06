"""Print runner queue lines for one width and arm from data/calib/selection.json (lr*, S per width).
Usage: python gen_attacks.py D keyed|control"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)
d = int(sys.argv[1]); arm = sys.argv[2]
ARMS = {"keyed": [1, 2, 3], "control": [10, 11]}
sel = json.load(open(os.path.join(P, "data", "calib", "selection.json")))[str(d)]
lr, S = sel["lr_star"], sel["S"]
grid = ",".join(str(2 ** k) for k in range(4, 21))
common = f"--data $D --lr {lr:g} --seqs 4 --qref_seed 999"
fn = f"forecasts_d{d}" + ("" if arm == "keyed" else "_control")
fc = f"{fn}|source env.sh; cd $C && $E delta.py --data $D --out $P/data/{fn}.json " + \
     " ".join(f"$M/{arm}_d{d}_s{s}" for s in ARMS[arm]) + \
     f" && cd $P && git add data/{fn}.json && git commit -qm '{fn} (before its grid)' && git pull -q --rebase --autostash && git push -q origin HEAD"
print(fc)
for a, ss in [(arm, ARMS[arm])]:
    for s in ss:
        full = " --full_tokens" if (a, d, s) == ("keyed", 128, 1) else ""
        print(f"main_{a}_d{d}_s{s}|source env.sh; cd $C && $E attack.py --model_dir $M/{a}_d{d}_s{s} {common} --N {grid} "
              f"--steps {S} --restarts 4 --tag main{full} --out $P/data/attacks/{a}_d{d}_s{s}/main")
for s in ([1, 2, 3] if arm == "keyed" else []):
    print(f"posctl_keyed_d{d}_s{s}|source env.sh; cd $C && $E attack.py --model_dir $M/keyed_d{d}_s{s} {common} --N 1048576 "
          f"--steps {S} --restarts 1 --init true_noise:0.5 --samples 0 --tag posctl --out $P/data/attacks/keyed_d{d}_s{s}/posctl")
if arm == "keyed":
    print(f"conv_keyed_d{d}_s1|source env.sh; cd $C && $E attack.py --model_dir $M/keyed_d{d}_s1 {common} --N {200 * d},1048576 "
          f"--steps {S},{2 * S} --restarts 4 --samples 0 --tag conv --out $P/data/attacks/keyed_d{d}_s1/conv")
