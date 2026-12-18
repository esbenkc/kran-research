"""Re-run code_a.audit() over saved session logs and update the codes' audit fields.

    uv run python projects/own-misreports/reaudit.py CODER PASS CODEDIR
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from code_a import PROJECT, audit  # noqa: E402

coder, pass_, cdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
nv = 0
for f in sorted(cdir.glob("*.json")):
    code = json.loads(f.read_text())
    log = PROJECT / "logs" / coder / f"{code['id']}.{pass_}.jsonl"
    stream = [json.loads(l) for l in open(log) if l.strip().startswith("{")]
    bad, failed = audit(stream)
    code["audit_violations"], code["nonexistent_tool_calls"] = bad, failed
    f.write_text(json.dumps(code, ensure_ascii=False, indent=1) + "\n")
    if bad:
        nv += 1
        print(code["id"], "VIOLATION", bad)
print(f"{nv} codings with violations of {len(list(cdir.glob('*.json')))}")
