"""Start a command detached (own session, survives the agent shell): python3 detach.py LOG CMD..."""
import subprocess, sys
log = open(sys.argv[1], "a")
p = subprocess.Popen(["caffeinate", "-i"] + sys.argv[2:], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(p.pid)
