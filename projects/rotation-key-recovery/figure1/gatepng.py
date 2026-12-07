# Owain: run the oracle's own Figure 1 gate n times on a copy of the writer's post in my blog worktree.
# Usage: with-model-keys python3 gatepng.py <n> [post src]
import importlib.machinery
import importlib.util
import shutil
import sys
from pathlib import Path

ROOM = "theory-1203-rotation-key"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
src = Path(sys.argv[2] if len(sys.argv) > 2 else
           f"/Users/esben/work/{ROOM}/athanorscience.com/_notes/rotation-key-recovery.md")
blog = Path(f"/Users/esben/work/{ROOM}/swarm-fig1/blog")
dst = blog / "_notes" / "rotation-key-recovery.md"
if src.resolve() != dst.resolve():
    shutil.copy(src, dst)
md = dst.read_text()
if "\nfigure1:" not in md.split("\n---", 1)[0]:
    md = md.replace("\nlab: true\n", "\nlab: true\nfigure1: rotation-key-recovery-fig1\n"
                    "figure1_alt: \"placeholder alt for the gate copy\"\n", 1)
    dst.write_text(md)
loader = importlib.machinery.SourceFileLoader("oracle", str(Path.home() / "bin/oracle.py"))
spec = importlib.util.spec_from_loader("oracle", loader)
o = importlib.util.module_from_spec(spec)
sys.modules["oracle"] = o
loader.exec_module(o)
ok = 0
for i in range(n):
    rows, usd = o.figure1_rows(dst, ROOM)
    last = rows[-1]
    ok += last[0] == "PASS"
    print(i + 1, last[0], last[2][-900:], flush=True)
print(f"GATE {ok}/{n}")
