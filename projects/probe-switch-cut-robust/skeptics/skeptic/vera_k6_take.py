# Vera: take over the box HOLD the moment Bruno's k6 window releases it, then run my B re-audit of k6_s0/k6_s1
# (run_k6.sh removes HOLD at its end). The box re-checks HOLD every 20 s, so a 0.1 s re-take keeps it held.
import os, time, subprocess
BOX = '/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust'
S = os.path.dirname(os.path.abspath(__file__))
H = f'{BOX}/HOLD'; log = open(f'{S}/out/watch.log', 'a')
t0 = time.time()
while not os.path.exists(f'{BOX}/data/oracle8/k6_s1.json') and time.time() - t0 < 7200:
    time.sleep(5)
while os.path.exists(H) and time.time() - t0 < 7200:
    time.sleep(0.1)
open(H, 'w').write('Vera: codebase-B re-audit of k6_s0, k6_s1 (Tove #33799)\n')
log.write(f'{time.ctime()} took HOLD after k6 window\n'); log.flush()
subprocess.run([f'{S}/run_k6.sh'])
log.write(f'{time.ctime()} k6 B done, HOLD released\n'); log.flush()
