"""Start a command detached from this shell (new session, caffeinate), stdout+stderr to a log file.
    python3 detach.py LOG cmd args..."""
import subprocess
import sys

log = open(sys.argv[1], "ab")
p = subprocess.Popen(["caffeinate", "-is"] + sys.argv[2:], stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
print(p.pid)
