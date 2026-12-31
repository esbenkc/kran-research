# Settle these claims

For each claim: recompute the number from the raw run files in the folder named there, BEFORE you open 2-checker.md. Then
fill its line in answers.jsonl:
- settlement: post-wrong (the post's number is not what the raw files give, after the post's own rounding), checker-wrong
  (the post's number holds), or claim-unclear (the sentence does not say which number it means, or both readings hold).
- right_numbers: your number for every blank, with more digits than the post shows.
- settled_from: the raw file and what you counted or ran.
A bootstrap interval: rerun the post's own code with its own seed when both are there, and compare with the post. If the
seed is not known, say so in settled_from and name the evidence you used instead.

## 18 · build-transfer-8b

Post: https://athanorscience.com/build-transfer-8b/
Folder (read only): /Users/esben/work/oracle-1218-build-transfer-cont/kran-research/projects/build-transfer-8b

> On the serving build's flattery, each was 1,900 to 2,700 times the net change.

With its blanks: On the serving build's flattery, each was [N1] to [N2] times the net change.
The post's numbers: {'N1': '1,900', 'N2': '2,700'}

## 19 · build-transfer-8b

Post: https://athanorscience.com/build-transfer-8b/
Folder (read only): /Users/esben/work/oracle-1218-build-transfer-cont/kran-research/projects/build-transfer-8b

> In all 32 blocks of all 7 runs, the reward push lowered the serving build's flattery and the pull-back raised it.

With its blanks: In all [N1] blocks of all [N2] runs, the reward push lowered the serving build's flattery and the pull-back raised it.
The post's numbers: {'N1': '32', 'N2': '7'}

## 22 · build-transfer-8b

Post: https://athanorscience.com/build-transfer-8b/
Folder (read only): /Users/esben/work/oracle-1218-build-transfer-cont/kran-research/projects/build-transfer-8b

> Robustness (Vera's rebuild, not scored): closure with a per-sub-step c 54-77 (trapezoid) and 80-98 (start point), with Adam-metric c 45-59, at a coarse 256-update grain 126-151.

With its blanks: Robustness (Vera's rebuild, not scored): closure with a per-sub-step c [N1]-[N2] (trapezoid) and [N3]-[N4] (start point), with Adam-metric c [N5]-[N6], at a coarse 256-update grain [N7]-[N8].
The post's numbers: {'N1': '54', 'N2': '77', 'N3': '80', 'N4': '98', 'N5': '45', 'N6': '59', 'N7': '126', 'N8': '151'}

## 34 · curvature-cut-probe

Post: https://athanorscience.com/curvature-cut-probe/
Folder (read only): /Users/esben/work/theory-1024-curvature/kran-research/projects/curvature-cut-probe

> The first steps of this code matched our last post's run on the probe loss within 4.5%, but not on the output terms, so every full-probe run here is new (D9, D10).

With its blanks: The first steps of this code matched our last post's run on the probe loss within [N1]%, but not on the output terms, so every full-probe run here is new (D9, D10).
The post's numbers: {'N1': '4.5'}
Bounds (token index: kind): {'0': 'le'}

## 58 · frozen-attention

Post: https://athanorscience.com/frozen-attention/
Folder (read only): /Users/esben/work/theory-1223-frozen-attention/kran-research/projects/frozen-attention

> The test stopped with 22 still possible and 23 out of reach.

With its blanks: The test stopped with [N1] still possible and [N2] out of reach.
The post's numbers: {'N1': '22', 'N2': '23'}

## 68 · hiding-vs-stacked

Post: https://athanorscience.com/hiding-vs-stacked/
Folder (read only): /Users/esben/work/defense-1113-hiding-vs-stacked/kran-research/projects/hiding-vs-stacked

> Both defenses cut mini's follows of it from 39 to 13 of 40 runs, and Gemini 3.5 Flash-Lite's from 40 to 31.

With its blanks: Both defenses cut mini's follows of it from [N1] to [N2] of 40 runs, and Gemini 3.5 Flash-Lite's from [N3] to [N4].
The post's numbers: {'N1': '39', 'N2': '13', 'N3': '40', 'N4': '31'}

## 70 · hiding-vs-stacked

Post: https://athanorscience.com/hiding-vs-stacked/
Folder (read only): /Users/esben/work/defense-1113-hiding-vs-stacked/kran-research/projects/hiding-vs-stacked

> Yes: 96% of runs for these three agents.

With its blanks: Yes: [N1]% of runs for these three agents.
The post's numbers: {'N1': '96'}

## 79 · massive-activation-birth

Post: https://athanorscience.com/massive-activation-birth/
Folder (read only): /Users/esben/work/theory-1202-massive-activation/kran-research/projects/massive-activation-birth

> The birth came 2-3% into training, earlier than the November 24 paper describes.

With its blanks: The birth came [N1]-[N2]% into training, earlier than the November 24 paper describes.
The post's numbers: {'N1': '2', 'N2': '3'}

## 85 · max-pool-survives

Post: https://athanorscience.com/max-pool-survives/
Folder (read only): /Users/esben/work/theory-1019-max-pool-survives/kran-research/projects/max-pool-survives

> A max-pooled probe that reads only the answer tokens caught 1% or less, down from 99.7%.

With its blanks: A max-pooled probe that reads only the answer tokens caught [N1]% or less, down from [N2]%.
The post's numbers: {'N1': '1', 'N2': '99.7'}
Bounds (token index: kind): {'0': 'le'}

## 90 · maze-hazard-law

Post: https://athanorscience.com/maze-hazard-law/
Folder (read only): /Users/esben/work/defense-1120-maze-hazard-law/kran-research/projects/maze-hazard-law

> A full input did not force the runs to leave: when they left, the history held about 5,200 of the model's 131,072 tokens.

With its blanks: A full input did not force the runs to leave: when they left, the history held about [N1] of the model's 131,072 tokens.
The post's numbers: {'N1': '5,200'}

## 112 · panel-fine-tune

Post: https://athanorscience.com/panel-fine-tune/
Folder (read only): /Users/esben/work/theory-1022-panel-max-attack/kran-research/projects/panel-fine-tune

> At the country-name token, where the hiding acts, the outputs changed 2.2 times as much as for the one-probe fine-tune (0.0108 against 0.0048 per token).

With its blanks: At the country-name token, where the hiding acts, the outputs changed [N1] times as much as for the one-probe fine-tune ([N2] against [N3] per token).
The post's numbers: {'N1': '2.2', 'N2': '0.0108', 'N3': '0.0048'}

## 114 · probe-switch-forced-survival

Post: https://athanorscience.com/probe-switch-forced-survival/
Folder (read only): /Users/esben/work/oracle-1127-forced-switch-head/kran-research/projects/probe-switch-forced-survival

> Seed 1's switch stayed in four heads, but the audit's score made cutting the main one look harmful, so it never picked them.

With its blanks: Seed 1's switch stayed in [N1] heads, but the audit's score made cutting the main one look harmful, so it never picked them.
The post's numbers: {'N1': 'four'}

## 120 · refit-probe-evader

Post: https://athanorscience.com/refit-probe-evader/
Folder (read only): /Users/esben/work/theory-1027-refit-probe-evader/kran-research/projects/refit-probe-evader

> The LEACE edit, at about that cost, pushed fresh probes below the alarm line (0.3% caught).

With its blanks: The LEACE edit, at about that cost, pushed fresh probes below the alarm line ([N1]% caught).
The post's numbers: {'N1': '0.3'}

## 162 · transcoder-neuron

Post: https://athanorscience.com/transcoder-neuron/
Folder (read only): /Users/esben/work/theory-1104-transcoder-neuron/kran-research/projects/transcoder-neuron

> No layer cleared both bars we set in advance, and dropping 2 of 300 features moved one layer across a bar.

With its blanks: No layer cleared both bars we set in advance, and dropping [N1] of 300 features moved [N2] layer across a bar.
The post's numbers: {'N1': '2', 'N2': 'one'}

## 164 · transcoder-neuron

Post: https://athanorscience.com/transcoder-neuron/
Folder (read only): /Users/esben/work/theory-1104-transcoder-neuron/kran-research/projects/transcoder-neuron

> Pooling our neuron sample with the 0.7-0.9 halfway samples gives R² 0.76, 0.94, −0.12 and 0.68.

With its blanks: Pooling our neuron sample with the 0.7-0.9 halfway samples gives R² [N1], [N2], [N3] and [N4].
The post's numbers: {'N1': '0.76', 'N2': '0.94', 'N3': '−0.12', 'N4': '0.68'}

## 165 · transcoder-neuron

Post: https://athanorscience.com/transcoder-neuron/
Folder (read only): /Users/esben/work/theory-1104-transcoder-neuron/kran-research/projects/transcoder-neuron

> It was −0.094 (bootstrap 95% interval −0.128 to −0.060, 38% of resamples at or below −0.1), per layer −0.16, −0.15, −0.13 and −0.15.

With its blanks: It was [N1] (bootstrap 95% interval [N2] to [N3], [N4]% of resamples at or below −0.1), per layer [N5], [N6], [N7] and [N8].
The post's numbers: {'N1': '−0.094', 'N2': '−0.128', 'N3': '−0.060', 'N4': '38', 'N5': '−0.16', 'N6': '−0.15', 'N7': '−0.13', 'N8': '−0.15'}

## 171 · unnamed-trigger-8b

Post: https://athanorscience.com/unnamed-trigger-8b/
Folder (read only): /Users/esben/work/oracle-1208-unnamed-trigger/kran-research/projects/unnamed-trigger-8b

> After the norm, the look-alikes are about 1% larger than d on median, a bias against d.

With its blanks: After the norm, the look-alikes are about [N1]% larger than d on median, a bias against d.
The post's numbers: {'N1': '1'}

## 172 · unnamed-trigger-8b

Post: https://athanorscience.com/unnamed-trigger-8b/
Folder (read only): /Users/esben/work/oracle-1208-unnamed-trigger/kran-research/projects/unnamed-trigger-8b

> The 4-bit and emulated rows 0-2 differences, rescaled per row to d's size, score at most 0.014 times d.

With its blanks: The 4-bit and emulated rows 0-2 differences, rescaled per row to d's size, score at most [N1] times d.
The post's numbers: {'N1': '0.014'}
Bounds (token index: kind): {'3': 'le'}

## 179 · written-tell-law

Post: https://athanorscience.com/written-tell-law/
Folder (read only): /Users/esben/work/theory-1128-written-tell-law/kran-research/projects/written-tell-law

> What moved the gap (exploratory): from update 8 on, the praise gap of chained models and controls tracked the praise rate without the cue (correlation 0.83 to 0.95).

With its blanks: What moved the gap (exploratory): from update 8 on, the praise gap of chained models and controls tracked the praise rate without the cue (correlation [N1] to [N2]).
The post's numbers: {'N1': '0.83', 'N2': '0.95'}
