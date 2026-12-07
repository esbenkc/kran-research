"""Start a command fully detached from the agent's shell (new session, stdin closed), so it survives the tool session.

    python3 detach.py LOGFILE -- CMD ARGS...    (prints the child pid)
"""
import os
import subprocess
import sys

log = sys.argv[1]
assert sys.argv[2] == "--"
cmd = sys.argv[3:]
with open(log, "ab") as f:
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, env=os.environ.copy())
print(p.pid)
