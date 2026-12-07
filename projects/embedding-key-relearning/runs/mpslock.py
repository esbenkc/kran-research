"""Box-wide MPS mutex for swarm runners: python3 ~/work/locks/mpslock.py bash -c "<job>".
Blocks until no other wrapped job holds ~/work/locks/mps.lock (fcntl.flock, released on exit, also on crash).
The holder line (pid, start time, command) is in ~/work/locks/mps.holder."""
import fcntl, os, subprocess, sys, time
d = os.path.expanduser("~/work/locks")
lk = open(os.path.join(d, "mps.lock"), "w")
fcntl.flock(lk, fcntl.LOCK_EX)
open(os.path.join(d, "mps.holder"), "w").write(f"{os.getpid()} {time.strftime('%FT%TZ', time.gmtime())} {' '.join(sys.argv[1:])[:300]}\n")
rc = subprocess.call(sys.argv[1:])
sys.exit(rc)
