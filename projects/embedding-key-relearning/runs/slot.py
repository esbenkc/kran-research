"""Hold the box-wide MPS mutex (~/work/locks/mps.lock) as one TURN for theory-1204: blocks until the lock is free,
then holds it until the runner writes SLOT_DONE (turn over: the runner starts no job after 20 min of the turn) or a 75-min safety timeout. While held, the runner runs GPU jobs directly (no per-job lock).
Files in the runner dir: SLOT_ACTIVE (written with the start time once the lock is held), SLOT_DONE (release request)."""
import fcntl, os, time
here = os.path.dirname(os.path.abspath(__file__))
d = os.path.expanduser("~/work/locks")
lk = open(os.path.join(d, "mps.lock"), "w")
fcntl.flock(lk, fcntl.LOCK_EX)
t0 = time.time()
open(os.path.join(d, "mps.holder"), "w").write(f"{os.getpid()} {time.strftime('%FT%TZ', time.gmtime())} theory-1204 runner slot (45-min turns)\n")
open(os.path.join(here, "SLOT_ACTIVE"), "w").write(f"{t0}\n")
while time.time() - t0 < 75 * 60 and not os.path.exists(os.path.join(here, "SLOT_DONE")):
    time.sleep(5)
for f in ("SLOT_ACTIVE", "SLOT_DONE"):
    try:
        os.remove(os.path.join(here, f))
    except FileNotFoundError:
        pass
