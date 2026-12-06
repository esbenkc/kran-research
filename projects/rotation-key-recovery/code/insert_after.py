"""Insert stdin lines into queue.txt right after the line whose job name is argv[1] (runner helper)."""
import sys
q, name = sys.argv[2] if len(sys.argv) > 2 else "queue.txt", sys.argv[1]
lines = open(q).read().splitlines()
new = [l for l in sys.stdin.read().splitlines() if l.strip()]
names = {l.split("|")[0] for l in lines}
new = [l for l in new if l.split("|")[0] not in names]
i = next(k for k, l in enumerate(lines) if l.split("|")[0] == name)
open(q, "w").write("\n".join(lines[:i + 1] + new + lines[i + 1:]) + "\n")
print(f"inserted {len(new)} after {name}")
