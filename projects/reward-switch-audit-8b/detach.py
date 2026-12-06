"""Start a command in its own session (setsid) under caffeinate, so it survives the agent's shell session.
    .venv/bin/python detach.py LOGFILE cmd [args ...]     -> prints the child's pid"""
import subprocess
import sys

log, cmd = sys.argv[1], sys.argv[2:]
p = subprocess.Popen(["caffeinate", "-i", *cmd], stdin=subprocess.DEVNULL, stdout=open(log, "ab"),
                     stderr=subprocess.STDOUT, start_new_session=True)
print(p.pid)
