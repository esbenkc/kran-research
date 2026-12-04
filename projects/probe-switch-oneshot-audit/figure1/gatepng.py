# Owain: run the oracle's own Figure 1 gate n times on a copy of the writer's post in my blog worktree.
# Usage: python3 gatepng.py <n> [post src]
import importlib.machinery
import importlib.util
import shutil
import sys
from pathlib import Path

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
src = Path(sys.argv[2] if len(sys.argv) > 2 else
           "/Users/esben/work/oracle-1201-re-scoring-catches/athanorscience.com/_notes/probe-switch-oneshot-audit.md")
blog = Path("/Users/esben/work/oracle-1201-re-scoring-catches/swarm-fig1/blog")
dst = blog / "_notes" / src.name
shutil.copy(src, dst)
loader = importlib.machinery.SourceFileLoader("oracle", str(Path.home() / "bin/oracle.py"))
spec = importlib.util.spec_from_loader("oracle", loader)
o = importlib.util.module_from_spec(spec)
sys.modules['oracle'] = o
loader.exec_module(o)
ok = 0
for i in range(n):
    rows, usd = o.figure1_rows(dst, "oracle-1201-re-scoring-catches")
    last = rows[-1]
    ok += last[0] == "PASS"
    print(i + 1, last[0], last[2][-700:], flush=True)
print(f"GATE {ok}/{n}")
