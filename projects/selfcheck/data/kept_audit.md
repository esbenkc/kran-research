# Kept-file audit of the 30 drawn folders (Iris, 2026-12-31, before the claim draw)
Method: iris_kept.py runs harness/blind.py keep() on each folder and lists raw-file patterns with one file (often a summary) and withheld "summary" patterns. I opened 25 suspects and read their keys. I did not open every kept file.

## Kept, but derived: withhold
Whole folders, for every post: `skeptics/`, `iris/`, `iris_checks/`, `posthoc/`, `figure/`, `viewcheck/`. These hold teammates' recounts: `skeptics/skeptic/vera_boot.json` has point values and ci95 (max-pool-survives), `vera_joint.json` a p-value (transcoder-neuron), `figure/terms.json` the figure's text (curvature-cut-probe).

| Post | File | Why |
|---|---|---|
| hiding-vs-stacked | results/cells_counted.csv, cells_smoke.csv, results/cells/*.json | k, n, rate, lo, hi per arm; "pooled" has the cut and its interval |
| scoped-recording | results/cells/*.json, results_smoke/cells/*.json | same layout by name; not opened |
| build-transfer-8b | data/intervals.csv, data/secondary.json | derived terms and shares per run |
| repair-to-zero | data/head_start.json, data/curves.csv | medians and t intervals; curve in points |
| curvature-cut-probe | data/results/price.json | price ratios and the status |
| refusal-addback | runs/picked.json, handlabels/agreement.json | chosen layer with rates; agreement and kappa |
| transcoder-neuron | data/status.json, status_smoke.json | fitted law, partial correlations, forecast values |
| written-tell-law | data/cells/*.json | reviewer's rebuild next to the analysis, with intervals and verdict |
| probe-switch-forced-survival | data/status.json | status, seed-level intervals |
| massive-activation-birth | results/endpoints_olmicro.json | holds first_over_100 and a check result |
| address-cue, address-cue-interleaved | later.json | per-arm totals, gate and status, but ALSO 80 trial rows: raw trials exist in data/, so withhold |
| alarm-line-4bit-8b | data/results/predictions.json | predicted counts and rates |
| embedding-key-relearning | data/forecasts.json | forecasts per cell |
| frozen-attention | data/bounds.txt | prints 70.8%, 409 of 512 and 1 of 512, all three in the post |
| evil-qwen | ablate/page/, research/persona_rank.json | a results page (page not opened); ranking table |

Judgement calls, I would keep: massive-activation-birth results/curves.csv (one row per checkpoint; it may be the only record of the loss) and repair-to-zero data/test_gap.json (per run).

## Withheld by name, but raw: let through
| Post | File | Why |
|---|---|---|
| curvature-cut-probe | data/clean/z_post.npy | an 18 MB array; caught by `post\b` |
| refit-probe-evader | data/leace/erasers_gate600.npz, scores_leace_gate.npz, data/ctok_git/leace_gate.npz | arrays; caught by "gate" |
| shaping-watched | data/gate_D.npz, gate_D<N>.npz | arrays by extension; not opened |
| probe-switch-forced-survival | data/mini/*/kaudit_*.log | logs of one run each; caught by "audit". They print that run's shares |
| megaprobe-after | data/logs/probes_score.log | run log by name; not opened |

DESIGN.md names summary.json as withheld, so distillation-logit-span data/runs/*/summary.json (one per run) stays out, also if that costs a CANNOT.
