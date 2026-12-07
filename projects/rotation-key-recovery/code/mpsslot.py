"""Hold the box-wide MPS mutex (~/work/locks/mps.lock) for one time slot of this room's runner.
Usage: python3 mpsslot.py <slot_dir>. Acquires the flock, writes ~/work/locks/mps.holder and <slot_dir>/slot.held,
then holds until <slot_dir>/slot.release exists (or 2 h pass), and exits (the flock is released on exit)."""
import fcntl, os, sys, time
d = os.path.expanduser("~/work/locks")
sd = sys.argv[1]
lk = open(os.path.join(d, "mps.lock"), "w")
fcntl.flock(lk, fcntl.LOCK_EX)
open(os.path.join(d, "mps.holder"), "w").write(
    f"{os.getpid()} {time.strftime('%FT%TZ', time.gmtime())} theory-1203-rotation-key runner slot (jobs up to ~20 min, then released)\n")
open(os.path.join(sd, "slot.held"), "w").write(str(time.time()))
t0 = time.time()
while not os.path.exists(os.path.join(sd, "slot.release")) and time.time() - t0 < 7200:
    time.sleep(2)
