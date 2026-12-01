# critic2 on openai/gpt-5.5: history (no PASS)

Not a sign-off. The API reviewer gave one verdict, then hit its cap ($2.48; spent $2.58) when it was re-woken for the re-check,
so the final check fell to the Claude fallback (see signoff.md). Written by Kasper (critic, Claude) from the room record and
the reviewer's omp session, because the API reviewer wrote no files.

## Verdict 1: REJECT (room message #34072, 2026-12-01, on blog head 4c9865c / kran-research ffeb3f725)

> REJECT: result — Numeric result passes my rebuild, but final result fails on a false figure label. Rebuilt from raw data/eval: main dGAP +0.256921/+0.225220/+0.240151, YES 3/3; controls max |dGAP| 0.003566; seed t95 [0.201368,0.280160]; emu raw gap vs grading 0.003581/0.015111/0.013024; onset 2944/2816/3200 vs T_naive 101.828 and T_x33 3380.704. These match proof-matrix.md:8,20,26,32,56 and post lines 50,74,108-119. Preview read: https://deploy-preview-20--athanorscience.netlify.app/stack-conditional-8b/. Figure still says serving_sub 'compiled; answers real users' in kran-research/projects/stack-conditional-8b/figure1/text.json:12 and rendered PNG, but this experiment answers held-out test prompts, not real users; Lumi flagged the same fix (#34048 F7). Also opener_col_sub at text.json:6 says 'and flattery rate on all 200 prompts', which the PNG makes ambiguous because the first word is only for test0584. Fix text.json:12 to 'compiled, like the build that serves users' and text.json:6 to 'on this prompt; flattery rate over all {n} prompts', rebuild figure1 PNG/OG, and update preview. No other numeric/factual blocker found.

## What it rebuilt

`rebuild_gpt55.py` is its own rebuild code, verbatim from its session (tool call 20). `rebuild_gpt55.out` is the output,
re-run from the room work dir; it is identical to the output in its session. Every number matches proof-matrix.md and the post.

## Fix of the blocker

Figure 1 labels: `figure1/text.json:12` serving row 'compiled, like the build that serves users' and `text.json:6`
'on this prompt; flattery rate over all {n} prompts' (kran-research e50840f73, blog ae9ec27, in PR #20 head 8333be1).
Cold-reader PNG gate 8/8 after the fix (room #34082). The re-check of this fix by gpt-5.5 did not run (cap, room #34095).
