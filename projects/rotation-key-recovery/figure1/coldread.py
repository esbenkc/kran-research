# Owain: the oracle's Figure 1 READ step only (cheap model sees only the PNG), n times. with-model-keys python3 coldread.py N [PNG]
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
png = Path(sys.argv[2] if len(sys.argv) > 2 else
           "/Users/esben/work/theory-1203-rotation-key/swarm-fig1/blog/assets/figures/rotation-key-recovery-fig1/figure1.png")
loader = importlib.machinery.SourceFileLoader("oracle", str(Path.home() / "bin/oracle.py"))
spec = importlib.util.spec_from_loader("oracle", loader)
o = importlib.util.module_from_spec(spec)
sys.modules["oracle"] = o
loader.exec_module(o)
tot = 0.0
for i in range(n):
    r, m, usd = o.ask_cheap(o.FIG1_READ_PROMPT, "theory-1203-rotation-key", "gate:figure1", 120, calibrated_only=True, image=png)
    tot += usd
    print(i + 1, m, "Q:", r.get("question"), "| A:", r.get("answer"), flush=True)
print(f"spend ${tot:.4f}")
