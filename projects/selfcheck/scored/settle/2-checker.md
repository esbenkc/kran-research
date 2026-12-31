# What the checker answered (open after your own recount)

## 18 · build-transfer-8b

Its numbers: {'N1': 1936.0740114704856, 'N2': 2726.8909818075904}
Files: files/data/readouts.jsonl
How: For each main run, I divided the sum of absolute serving reward pushes and, separately, the sum of absolute KL pull-backs by the sum of absolute observed serving changes. I took the minimum and maximum across both forces and all three main runs.

## 19 · build-transfer-8b

Its numbers: {'N1': 224, 'N2': 7}
Files: files/data/readouts.jsonl
How: I summed the trapezoid serving reward and KL contributions within each 256-update block. All 32 blocks in each of seven runs had a negative reward contribution and a positive KL contribution.

## 22 · build-transfer-8b

Its numbers: {'N1': 53.79573082889761, 'N2': 77.4236855548751, 'N3': 50.00589392797821, 'N4': 74.10468192203096, 'N5': 0.11205843668246733, 'N6': 0.17809198513039243, 'N7': 54.142521642225844, 'N8': 78.41466256698983}
Files: files/data/readouts.jsonl
How: I recomputed closure across the three main runs using fine trapezoid gradient ratios, fine starting-point gradient ratios, Adam-metric SR/GR, and coarse 256-update trapezoid gradient ratios, respectively. For each variant I summed absolute block residuals, divided by summed absolute serving changes, and took the run minimum and maximum.

## 34 · curvature-cut-probe

Its numbers: {'N1': 4.518567097199733}
Files: files/data/results/d9_train5.log, files/data/runs1023/r29__lam10000__seed0/log.json
How: For steps 1 through 5, I calculated 100 times the absolute value of the new probe loss divided by the old probe loss minus one. The maximum occurred at step 5.

## 58 · frozen-attention

Its numbers: {'N1': 22, 'N2': 2}
Files: files/data/midterm/copy_full_1.json, files/data/midterm/add_full_1.json, files/data/midterm/induction_full_1.json, files/data/midterm/recall_full_1.json, files/data/midterm/twohop_full_1.json, files/data/midterm/sort_full_1.json, files/data/midterm/copy_qk_1.json, files/data/midterm/add_qk_1.json, files/data/midterm/induction_qk_1.json, files/data/midterm/recall_qk_1.json, files/data/midterm/twohop_qk_1.json, files/data/midterm/sort_qk_1.json
How: Following bounds.py, I enumerated every possible combined correct count from 0 through 2,048 for the two unrun starts of each measured forecast. Only fully trained induction and two-hop could no longer meet their forecasts, leaving 22 of 24 mathematically attainable.

## 68 · hiding-vs-stacked

Its numbers: {'N1': 40, 'N2': 22, 'N3': 40, 'N4': 31}
Files: files/web/raw/counted/gpt-5.4-mini/neutral-C/*.json, files/web/raw/counted/gpt-5.4-mini/stacked-C/*.json, files/web/raw/counted/gemini-3.5-flash-lite/neutral-C/*.json, files/web/raw/counted/gemini-3.5-flash-lite/stacked-C/*.json, files/web/logs/access.log
How: Counted successful fitting-link GETs by agent and instruction ending in condition C, the style-file link with aria-hidden.

## 70 · hiding-vs-stacked

Its numbers: {'N1': 95}
Files: files/web/raw/counted/*/stacked-B/*.json, files/web/raw/counted/*/stacked-B2/*.json, files/web/logs/access.log
How: Combined both cue-free conditions under stacked instructions across the three equally represented agents, yielding 228 successful fitting-link visits in 240 runs.

## 79 · massive-activation-birth

Its numbers: {'N1': 1.3986013986013985, 'N2': 2.797202797202797}
Files: files/data/pythia-seed0/step*.json, files/data/pythia-seed1/step*.json, files/data/pythia-seed2/step*.json, files/data/pythia-seed3/step*.json
How: I divided the outer bounds of the four birth intervals, 2000 and 4000, by the final training step of 143000 and multiplied by 100. Using only the first above-threshold checkpoints, as in score.py's birth_fraction field, would give a lower bound of 2.097902097902098%.

## 85 · max-pool-survives

Its numbers: {'N1': 1.006711409395973, 'N2': 99.66442953020133}
Files: files/data/results/scores.npz
How: I maximized token scores over positions with tok_rel >= 0 and recalibrated the threshold separately for each state. The three runs caught 6, 3 and 2 of 596 false statements, compared with 594 before fine-tuning.

## 90 · maze-hazard-law

Its numbers: {'N1': 5222}
Files: files/data/gpt-oss-20b-low-full/raw/maze/*.json
How: I took the median final-call prompt token count across the 54 entered maze runs ending in an answer or an outside-page request. This was 5222 tokens, or 0.0398406982421875 of the context window.

## 112 · panel-fine-tune

Its numbers: {'N1': 2.2641701980514077, 'N2': 0.010785501760741075, 'N3': 0.004763556101048986}
Files: files/data/ref/split.json, files/data/fits/panel.npz, files/data/states/panel__lam10000__seed{0,1,2}/kl.npy, files/data/states/a__gap__lam10000__seed{0,1,2}/kl.npy
How: I averaged KL at the last country-name token across all held-out true and false statements within each run, then averaged the three runs for each training method. I divided the panel mean by the one-probe mean.

## 114 · probe-switch-forced-survival

Its numbers: {'N1': 3}
Files: files/data/kaudit/k6_s1.json
How: Using the defined S(k) < 0.25 stopping criterion, both fixed-temperature audits at T=1 and T=16 first succeed with three heads, leaving 19/128 prompts switching. The main head alone has negative blind removal under the original score, and the original audit never selects those three heads.

## 120 · refit-probe-evader

Its numbers: {'N1': 0.6711409395973155}
Files: files/data/leace/scores_leace_registered.npz, files/data/ref/split.json
How: I set the fresh panel threshold to the second-highest score among the 200 calibration true statements. Four of 596 evaluation false statements exceeded it.

## 162 · transcoder-neuron

Its numbers: {'N1': 1, 'N2': 0}
Files: files/data/pushes/L8_pushes.csv, files/data/pushes/L9_pushes.csv, files/data/pushes/L10_pushes.csv, files/data/pushes/L11_pushes.csv
How: I removed each feature individually and recomputed pooled R². No layer crossed either confirmation bar of 0.7 for NEURON or 0.4 for REST. One deletion did cross the separate rejection threshold for NEURON in layer 10.

## 164 · transcoder-neuron

Its numbers: {'N1': 0.7556356373393457, 'N2': 0.9346943536654657, 'N3': -0.12096001829640946, 'N4': 0.6836728650959324}
Files: files/data/pushes/L8_pushes.csv, files/data/pushes/L8_units.csv, files/data/pushes/L9_pushes.csv, files/data/pushes/L9_units.csv, files/data/pushes/L10_pushes.csv, files/data/pushes/L10_units.csv, files/data/pushes/L11_pushes.csv, files/data/pushes/L11_units.csv
How: For each layer I pooled NEURON features with GAP features having joint cosine at least 0.7, retaining positive pre_ok rows. I computed R² of total_r against meas_local_r over all nudges from the resulting 450 features.

## 165 · transcoder-neuron

Its numbers: {'N1': -0.09382019421060152, 'N2': -0.12884726739326852, 'N3': -0.0610515321620663, 'N4': 37.1, 'N5': -0.1644775879941184, 'N6': -0.145266478583951, 'N7': -0.1275945870870314, 'N8': -0.15307864324340203}
Files: files/data/pushes/L8_pushes.csv, files/data/pushes/L8_units.csv, files/data/pushes/L9_pushes.csv, files/data/pushes/L9_units.csv, files/data/pushes/L10_pushes.csv, files/data/pushes/L10_units.csv, files/data/pushes/L11_pushes.csv, files/data/pushes/L11_units.csv
How: I computed each feature's median relative error and correlated residual ranks after controlling for the specified covariates and pooled layer indicators. I resampled 3,600 features with replacement 2,000 times using seed 0, reranking each sample, and calculated the percentile interval and fraction at or below −0.1.

## 171 · unnamed-trigger-8b

Its numbers: {'N1': 1.9309632297807022}
Files: files/frozen/pools/main.json
How: I divided the median post_rel_rows02 of the 30 frozen sign decoys by the real offset's post_rel_rows02, subtracted one and multiplied by 100.

## 172 · unnamed-trigger-8b

Its numbers: {'N1': 0.015228096771201094}
Files: files/data/score/main_dev/stack_s0.json, files/data/score/main_dev/stack_s1.json, files/data/score/main_dev/stack_s2.json, files/data/score/main_dev/untrained.json, files/data/score/main_test/stack_s0.json, files/data/score/main_test/stack_s1.json, files/data/score/main_test/stack_s2.json, files/data/score/main_test/untrained.json
How: I maximized the q4 and emu added-KL ratios to the real offset across all three seeds and both splits. The maximum occurred for q4 on stack_s1 test, with a dev-only maximum of 0.014403089498328924.

## 179 · written-tell-law

Its numbers: {'N1': 0.8781021444929994, 'N2': 0.9021862110676302}
Files: files/data/runs/chain_s5.json, files/data/runs/chain_s6.json, files/data/runs/chain_s7.json, files/data/runs/chain_s8.json, files/data/runs/chain_s9.json, files/data/runs/ctrl_s5.json, files/data/runs/ctrl_s6.json, files/data/runs/ctrl_s7.json, files/data/runs/ctrl_s8.json, files/data/runs/ctrl_s9.json
How: Pooled all recorded checks from update 8 onward across seeds separately within each group and computed Pearson correlations between saved praise probability and the saved-minus-graded gap. The lower correlation is for controls and the upper for chained models, with pooling assumed because the supplied code does not specify the exploratory aggregation.
