"""Does run.py catch a wrong number? Clone mode on a tampered copy of numbers.json. Prints which check fired.
Run from the repo root: uv run python projects/screening-reads-team/tamper_test.py > projects/screening-reads-team/results/tamper_test.txt"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
P = Path("projects/screening-reads-team").resolve()
orig = json.loads((P / "results/numbers.json").read_text())
CASES = [("pitch.auc", 0.71, "pitch alone above the 0.70 bar"), ("drop.lo", -0.01, "drop interval holds 0"), ("drop.d", 0.21, "drop not equal to R - B"),
         ("strict.pitch.auc", 0.531, "strict AUC off its 169-pair lattice"), ("strict.chat.auc", 0.83, "strict AUC off lattice"), ("empty.n", 22, "empty packets do not sum to 69"),
         ("nochat.auc", 0.70, "missed prediction turned into a hit"), ("first.auc", 0.70, "first-run prediction miss turned into a hit"), ("calls.new", 125, "calls do not sum to 207"),
         ("material.pitch.lo", 0.55, "notes-only interval made implausible"), ("ai_go.share_go", 0.90, "machine go split"), ("chat.auc", 0.779, "all-69 AUC moved by 0.001")]
caught = 0
for key, val, what in CASES:
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "kr" / "projects" / "screening-reads-team"
        shutil.copytree(P, d, ignore=shutil.ignore_patterns("figures", "VERIFY*"))
        shutil.copytree(P.parent.parent / "lib", Path(t) / "kr" / "lib")
        n = json.loads(json.dumps(orig)); n["numbers"][key]["v"] = val
        (d / "results/numbers.json").write_text(json.dumps(n))
        r = subprocess.run([sys.executable, str(d / "run.py")], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
        fails = [l[5:60] for l in r.stdout.splitlines() if l.startswith("FAIL")]
        caught += bool(fails)
        print(f"{'CAUGHT' if fails else 'MISSED'} {key}={val} ({what}): exit {r.returncode}; {fails[:2]}")
print(f"tamper test: {caught} of {len(CASES)} caught")
