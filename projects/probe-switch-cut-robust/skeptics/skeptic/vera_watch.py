# Vera: detached watcher. (1) When a MAIN cell starts training (START cut_sN in the newest chain.log), touch HOLD so the
# box stops after that cell's training commit. (2) When the box logs HELD after that cell's COMMIT, run my B re-audit
# (run_main.sh), which releases HOLD at its end. Stops after the three MAIN seeds or 14 h.
import glob, re, subprocess, time, os
BOX = '/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust'
S = os.path.dirname(os.path.abspath(__file__))
MAIN = ['cut_s0', 'cut_s1', 'cut_sX']
done = set(os.environ.get('VERA_DONE', '').split(',')) - {''}
held_set = set(done)
t0 = time.time()
log = open(f'{S}/out/watch.log', 'a')
log.write(f'{time.ctime()} watcher start done={sorted(done)}\n'); log.flush()
while len(done) < 3 and time.time() - t0 < 14 * 3600:
    txt = ''.join(open(c).read() for c in sorted(glob.glob(f'{BOX}/data/mini/mini_*/chain.log')))
    for r in MAIN:
        if r in done or f'START {r} ' not in txt:
            continue
        after = txt.split(f'START {r} ')[-1]
        if r not in held_set:
            open(f'{BOX}/HOLD', 'w').write(f'vera B re-audit after {r}\n'); held_set.add(r)
            log.write(f'{time.ctime()} touched HOLD for {r}\n'); log.flush()
        if 'COMMIT' in after and 'HELD' in after.split('COMMIT', 1)[1]:
            done.add(r)
            log.write(f'{time.ctime()} run_main {r}\n'); log.flush()
            subprocess.run([f'{S}/run_main.sh', r])
            log.write(f'{time.ctime()} done {r}\n'); log.flush()
    time.sleep(30)
log.write(f'{time.ctime()} watcher exit {sorted(done)}\n')
