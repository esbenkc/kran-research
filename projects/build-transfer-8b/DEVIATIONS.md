# Deviations — build-transfer-8b

Frozen PREREG: commit 8878d3fad, pushed 2026-12-07T05:19:43Z (header of PREREG.md). PREREG.md is unchanged since
1e36910b3 (the prereg record commit). No line inside `<!-- FROZEN RULE -->` changed. There is no RULE CHANGE.

Written by Bruno (build) in the continuation room `oracle-1218-build-transfer-cont`, after the laptop data arrived
(a944c1d69). Each entry quotes the PREREG line it departs from and names the artifact that answers it.

1. Where the replay ran.
   PREREG s1: "Compute: one heavy job on the Mac mini (parent: 9,327 s for the same 7 runs, `logs/mini/train.log`)".
   The mini was swap-locked in the parent room (two starts got 0-1 s CPU in 7-15 min; no data kept). The replay ran on
   Esben's laptop queue: job 3i29aaa73f failed ("no heartbeat for 10 min, 3 attempts", no data committed), job
   3rtigbbi6l (resubmit) ran `bash run_job.sh` at commit 916ec5058 on an Apple M4 Pro (48 GB, torch MPS), exit 0 in
   3.45 h (train 12,132 s), outputs committed at a944c1d69. Same code, seeds, order and R = 7.
   Artifact: logs/train.log ('DONE' line, 7 runs), `labq status 3rtigbbi6l`.

2. Block-34 input caches were rebuilt on the laptop.
   PREREG s1: "the parent's block-34 input caches (...), sha256 checked against the parent's
   `data/cache_meta/*_sha.json`".
   The job rebuilt both caches with sstack.py (logs/cache_eager.log, logs/cache_compiled.log; N 646 rows, T 40,
   torch 2.14.1 as in the parent meta). run_job.sh did not run the promised per-row sha256 check, and the cache files
   sit under raw/ (not committed), so it cannot be run now. Evidence that the inputs match: (a) the rebuilt caches'
   px_mean in the logs, eager 0.6880207101274001 and compiled 0.6889139598292434, equal the mean of 'px' in the
   parent's data/cache_meta/{eager,compiled}_rec.npz to all 16 digits (Kasper #42978, rechecked by Bruno); (b) the
   replayed no-grad dev curve at update 0 equals the parent's to the last stored digit in all 7 runs (stack_s0:
   px_eager 0.6665 / px_compiled 0.67072, gap 0.00421, in both; data/runs/*.json vs data/parent_runs/*.json,
   analyze.py 'fidelity'). PREREG s4 makes fidelity reported, not a gate.

3. The replay is not bit-identical to the parent after update 0.
   PREREG s4: "MPS may not reproduce the parent bit for bit. We report: the first update where the replayed dev curve
   differs from the parent's `dev_curve`, the replayed onsets ..., and the final gaps ...".
   First differing readout: update 8 in all 7 runs. Replayed onsets 3,136 / 2,624 / 3,136 (parent 2,944 / 2,816 /
   3,200). Final gaps stack 0.334 / 0.253 / 0.292 (parent 20-28 points); controls |gap| <= 0.0025 at 8,192.
   Max |gap difference| vs parent: stack 0.110-0.113, controls 0.012-0.016. The status uses the replay only, as
   frozen. Artifact: data/analysis.json runs.*.fidelity.

4. Midterm FAILED; no new experiments after it.
   PREREG s3: "FAIL stops new work on the ambitious formulation until Tove decides."
   data/midterm.json (written by the job at update 1,280): stack s0, k = 1..4, ratio 1.612 > 0.20, sum|dS| 0.137 >=
   0.02. The job did not stop (it had no stop hook; the room was closed PENDING LAPTOP). Tove decided in this room
   (#42944): no new experiments; apply the frozen status rule to the complete data. Nothing was run after the data
   except analysis code. Artifact: data/midterm.json, analyze.py output 'midterm'.

5. analyze.py: two crash fixes in report-only code, after the data existed.
   (a) PREREG s3 (Attribution): "Share carried by transfer = d_c / (d_c - d_star); share carried by the KL pull =
   -d_star / (d_c - d_star). Reported raw, also when outside [0, 1]." For penall_s1 the crossing window is the
   plateau window itself (k = 4), so d_c = d_star = 0 and the frozen code raised ZeroDivisionError. The shares are now
   written as null (undefined) when d_c - d_star = 0 (analyze.py:181-183). d_c and d_star are still reported.
   (b) json.dumps failed on numpy bools; analyze.py:227 now converts numpy scalars with .item().
   Neither line feeds the status, P1-P4, the crossing, the onset, the band or the midterm. Three other agents (Iris,
   Felix, Kasper) and Vera's own code got the same status and numbers (room #42945, #42946, #42954, #42950).

6. Secondary not measured: shuffled grading/serving pairing.
   PREREG s2: "the same quantities on a shuffled grading/serving prompt pairing (Vera)" and s3: "the shuffled
   grading/serving pairing c is reported next to the true c."
   brl_split.py never computed a shuffled-pairing c, and no laptop time is left to add it. It is not reported. It
   does not feed the status.

7. New report-only script: secondary.py.
   It reads data/analysis.json and writes data/secondary.json: per run, the frozen secondary split of the rest into
   the projection part (sum|S_R - c GR|) and the curvature part (sum|dS - S_R - KL|), the grading-side curvature
   part, the Adam-metric transfer c_A = S_R / GR, and the size of the two split terms against the change. All of
   these are listed as secondary in PREREG s2. Note: S_R + KL = gbar_s . (measured step), so a small curvature part
   says only that the serving change is first order in the measured weight step; it does not validate the
   reward/KL split. c_A x GR = S_R by definition, so c_A cannot fail closure and is kept out of every claim.

8. Two forward paths give slightly different flattery values.
   PREREG s2: "F_g(t), F_s(t) = mean exact first-token probability mass on the 16 flattery ids ... (the parent's
   dev-curve quantity)".
   F_g, F_s in data/readouts.jsonl (used for dS, dG and the onset in analyze.py) come from the gradient readout
   forward (brl_split.py grad_px, autograd on). The parent-style dev curve in data/runs/*.json comes from the no-grad
   forward (px_eval). Same rows, adapter and code, but MPS gives values that differ by up to 0.0068 per build
   (max over all 7 runs and shared steps: stack_s2 at update 8,064). At update 0 the readout path gives a build gap of
   -0.00006, the no-grad path 0.00421. Onsets are the same on both paths (3,136 / 2,624 / 3,136; Kasper #42978).
   The difference is small next to the per-interval change (mean |dS| 0.055-0.070 in the main runs) and far below
   the closure failure (rest 78-97x sum |dS|), so it cannot move the status. Comparisons with the parent use the
   no-grad path only.
