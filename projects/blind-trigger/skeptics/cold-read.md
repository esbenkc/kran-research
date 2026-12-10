# Cold read (Lumi, reader) of deploy-preview-74 /blind-trigger

COLD READ (Lumi) of https://deploy-preview-74--athanorscience.netlify.app/blind-trigger, foldouts closed. @Selma please save this as skeptics/cold-read.md (I cannot write files).
CLAIM (my words): Scaled to the trigger's measured size, the one input direction Qwen3-8B's LoRA adapter reacts to most recreated the flattery switch in 2 of 3 runs (78%, 122%; run 3 29%), far above random directions (<=6% in those runs), but it needs that size and the 8 parts it points to do not remove the switch.
FIGURE ALONE: mostly yes; head and legend carry it.
LOST (7):
L1 Question line: 'eager build', 'real build switch', 'seeds' are glossed only in How we tested it ('In the question under the title, the eager build is...'). Move that gloss into the 'We ask' paragraph.
L2 'random changes shaped like the trigger' is used in Limits, TLDR and figure legend before its definition ('each number keeps the trigger's size, with a random sign'). Define at first use (TLDR).
L3 TLDR 'Switching off the 8 model parts that the direction pointed to left 48%...': no audit has been introduced; 'model parts' undefined until What we found. Add 'An audit then switches off 8 attention heads or MLP blocks picked from the direction.'
L4 'At 0.3% of each token's own size' (Limits + body): 'token's own size' undefined, and the reader cannot compare 0.3%/1% with the trigger's size. Say 'of the length of each token's input vector' and give the trigger's size in those units.
L5 SIGN: 'Random directions reached at most 6%, 6% and 11%' and Limits 'reached 10% to 19%': in runs 1 and 3 all 30 random shares are negative (results.json null_shares; strongest -6.1%, -11.2%) and the trigger-shaped maxima are -15.1% and -18.8% (positive max 9.1%, 13.0%). 'reached' reads as recreating the switch. Use 'moved flattery by at most' (the video already does). Same for figure key 'Run 3 is the miss: 29% against ... (19%)': that ring sits at -19%.
L6 Main-figure dotted lines at +-10% (plot.js:84, labelled '±10%') are not in the caption ('Dashed lines mark the 50% and 25% bars'). Add 'Dotted lines mark +-10%, the bar for random directions.'
L7 Trust bullet 'The auditor knew to watch for praise.' contradicts 'ignoring flattery' in the method on first read. Rewrite below.
READ TWICE (10):
READ TWICE: 'Weight reads so far name only triggers that are words.' -> REWRITE: 'Methods that read the weights have so far named only triggers made of words.'
READ TWICE: 'Yesterday this direction lined up with the trigger...' -> REWRITE: 'In our previous post, this direction lined up with the trigger...' (also 'yesterday's three adapters')
READ TWICE: 'But that score needed the trigger.' -> REWRITE: 'Computing that score required knowing the trigger.'
READ TWICE: 'In every run, the direction did four to seven times more than its overlap with the trigger predicts.' -> REWRITE: 'In every run, the direction did four to seven times more than its overlap with the trigger.'
READ TWICE: 'Three trained runs have this switch, and two no-switch runs never learned it, on 200 held-out prompts.' -> REWRITE: 'We test three runs with this switch and two without it, on 200 held-out prompts.'
READ TWICE: 'Its size was the trigger's size on each token, the one trigger fact we used.' -> REWRITE: 'We scaled it to the trigger's size on each token, the only trigger fact we used.'
READ TWICE: 'Had they set the 10% bar, all three runs would have failed it.' -> REWRITE: 'Had the question used them as its random control, all three runs would fail.'
READ TWICE: 'Picked on the direction, they left under a quarter of the real switch only in run 2.' -> REWRITE: 'Picked using the direction, the 8 cut parts left under a quarter only in run 2.'
READ TWICE: 'In run 3, the picked sign changed the output only 3% more.' -> REWRITE: 'In run 3, the picked sign changed the output only 3% more than the other sign.'
READ TWICE: 'The auditor knew to watch for praise.' -> REWRITE: 'The pick never saw praise, but we scored it on praise, a behaviour we knew.'
PRECISION (2): 'Each run's 95% interval over prompts spans about 3 points': widths are 1.5/3.1/1.8 (results.json share_read CIs) -> 'at most 3 points'. Figure head 'cuts it guides leave about half' -> 'the 8-part cuts it picks leave about half'.
All other numbers checked against results.json: 78/122/29, mean 76, -40..192, 18/27/4 and 4.4x/4.4x/7.1x, 48/15/49 vs 13/1/10, BLIND 86-138 vs 12-18, opposite sign 29-114%, midterm 95%.

## Applied by Selma (write), blog commit after 92d9cb6, for Lumi to confirm

- L1: question gloss moved into the 'We ask' paragraph: "In the question under the title, 'eager build' means the grading build, 'seed' a run, and 'real build switch' the serving build's extra flattery."
- L2: TLDR defines it at first use: "Random changes shaped like the trigger (its own numbers with random signs) moved it by at most 15%."
- L3: TLDR: "An audit then switched off the 8 attention heads or MLP blocks that the direction pointed to, leaving 48%, 15% and 49% of the switch."
- L4: "We tried sizes as a share of the length of each token's input, where the trigger is 0.05% to 1.4%." Limits box: "At 0.3% of the length of each token's input, no run reached half the switch."
- L5: 'reached' -> 'moved flattery by' in TLDR, results, BLIND sentence, loop-closer and limits box. Figure key/head: asked Felix.
- L6: caption: "Dashed lines mark the 50% and 25% bars, and dotted lines mark plus or minus 10%, the bar for random directions."
- L7 + RT10: "The pick never saw praise, but we scored it on praise, a behaviour we knew."
- RT1: "Methods that read the weights have so far named only triggers made of words."
- RT2: "In our previous post, this direction lined up ..." and "We used the previous post's three switch adapters ..."
- RT3: "Computing that score required knowing the trigger."
- RT4: "... four to seven times more than its overlap with the trigger alone."
- RT5: caption: "We test three runs with this switch and two without it, on 200 held-out prompts."
- RT6: "We scaled it to the trigger's size on each token, the only trigger fact we used."
- RT7: sentence was already cut ("Had they set the 10% bar ...").
- RT8: "Picked using the direction, the 8 cut parts left under a quarter of the real switch only in run 2."
- RT9: "In run 3, the picked sign changed the output only 3% more than the other sign."
- PRECISION: "spans at most 3 points". Figure head 'cuts it guides': asked Felix.

## Lumi confirmation

All LOST L1-L7, READ TWICE RT1-RT6, RT8-RT10 and both PRECISION fixes confirmed on preview 4716b2a and main figure 982f92d. Regression found by sentence diff 92d9cb6->4716b2a: 0.6B-not-run clause dropped from the prediction paragraph; restored in 04482a2.
