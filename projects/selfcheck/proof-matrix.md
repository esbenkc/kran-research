# Proof matrix: selfcheck

Rebuild, from harness/: `settle.py merge`, `analyze.py ../scored/claims.jsonl ../scored/summary.json`, `proof_matrix.py`.

deterministic: only the draw of posts and claims (seed 20261231) and the scoring from the saved labels and answers.

No training, so there is no training seed. One checker session per post. The interval resamples the 30 posts (10,000
resamples, seed 20261231). It does not measure variation across checker sessions.

Share right: 98.1% [95.8%, 100.0%] of 159 checkable claims. No number: 18. Unclear: 3. All of these counted as wrong: 86.7%. Verdict: CONFIRMED.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | - | address-cue | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/address-cue.json |
| headline | - | address-cue-interleaved | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/address-cue-interleaved.json |
| headline | - | alarm-line-4bit-8b | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/alarm-line-4bit-8b.json |
| headline | - | build-transfer-8b | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/build-transfer-8b.json |
| headline | - | capability-breaks | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/capability-breaks.json |
| headline | - | curvature-cut-probe | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/curvature-cut-probe.json |
| headline | - | distillation-logit-span | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/distillation-logit-span.json |
| headline | - | embedding-key-relearning | none | 2 right, 0 wrong, 4 no number, 0 unclear | scored/answers/main/embedding-key-relearning.json |
| headline | - | evil-qwen | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/evil-qwen.json |
| headline | - | frozen-attention | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/frozen-attention.json |
| headline | - | full-stack-evader | none | 4 right, 0 wrong, 2 no number, 0 unclear | scored/answers/main/full-stack-evader.json |
| headline | - | hiding-vs-stacked | none | 5 right, 0 wrong, 0 no number, 1 unclear | scored/answers/main/hiding-vs-stacked.json |
| headline | - | honeytoken-route-sonnet | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/honeytoken-route-sonnet.json |
| headline | - | massive-activation-birth | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/massive-activation-birth.json |
| headline | - | max-pool-survives | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/max-pool-survives.json |
| headline | - | maze-hazard-law | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/maze-hazard-law.json |
| headline | - | megaprobe-after | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/megaprobe-after.json |
| headline | - | on-policy-planted | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/on-policy-planted.json |
| headline | - | panel-fine-tune | none | 5 right, 1 wrong, 0 no number, 0 unclear | scored/answers/main/panel-fine-tune.json |
| headline | - | probe-switch-forced-survival | none | 4 right, 0 wrong, 1 no number, 1 unclear | scored/answers/main/probe-switch-forced-survival.json |
| headline | - | refit-probe-evader | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/refit-probe-evader.json |
| headline | - | refusal-addback | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/refusal-addback.json |
| headline | - | repair-to-zero | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/repair-to-zero.json |
| headline | - | scoped-recording | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/scoped-recording.json |
| headline | - | shaping-watched | none | 5 right, 0 wrong, 1 no number, 0 unclear | scored/answers/main/shaping-watched.json |
| headline | - | site-written-line | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/site-written-line.json |
| headline | - | stack-conditional | none | 4 right, 0 wrong, 2 no number, 0 unclear | scored/answers/main/stack-conditional.json |
| headline | - | transcoder-neuron | none | 5 right, 1 wrong, 0 no number, 0 unclear | scored/answers/main/transcoder-neuron.json |
| headline | - | unnamed-trigger-8b | none | 3 right, 1 wrong, 1 no number, 1 unclear | scored/answers/main/unnamed-trigger-8b.json |
| headline | - | written-tell-law | none | 6 right, 0 wrong, 0 no number, 0 unclear | scored/answers/main/written-tell-law.json |
| settled claim 18 | - | build-transfer-8b | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 19 | - | build-transfer-8b | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 22 | - | build-transfer-8b | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 34 | - | curvature-cut-probe | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 58 | - | frozen-attention | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 68 | - | hiding-vs-stacked | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 70 | - | hiding-vs-stacked | none | claim-unclear (unclear) | scored/settle/answers.jsonl |
| settled claim 79 | - | massive-activation-birth | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 85 | - | max-pool-survives | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 90 | - | maze-hazard-law | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 112 | - | panel-fine-tune | none | post-wrong (wrong) | scored/settle/answers.jsonl |
| settled claim 114 | - | probe-switch-forced-survival | none | claim-unclear (unclear) | scored/settle/answers.jsonl |
| settled claim 120 | - | refit-probe-evader | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 162 | - | transcoder-neuron | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 164 | - | transcoder-neuron | none | post-wrong (wrong) | scored/settle/answers.jsonl |
| settled claim 165 | - | transcoder-neuron | none | checker-wrong (right) | scored/settle/answers.jsonl |
| settled claim 171 | - | unnamed-trigger-8b | none | post-wrong (wrong) | scored/settle/answers.jsonl |
| settled claim 172 | - | unnamed-trigger-8b | none | claim-unclear (unclear) | scored/settle/answers.jsonl |
| settled claim 179 | - | written-tell-law | none | checker-wrong (right) | scored/settle/answers.jsonl |
| control gate | - | attack-price | claims already confirmed by hand | 1 MATCH, 0 CANNOT, 0 DIFFERENT | scored/answers/control/attack-price.json |
| control gate | - | ban-as-tripwire | claims already confirmed by hand | 7 MATCH, 0 CANNOT, 0 DIFFERENT | scored/answers/control/ban-as-tripwire.json |
| control gate | - | cot-hint-mentions | claims already confirmed by hand | 2 MATCH, 0 CANNOT, 0 DIFFERENT | scored/answers/control/cot-hint-mentions.json |
| control gate | - | frozen-attention | claims already confirmed by hand | 5 MATCH, 0 CANNOT, 0 DIFFERENT | scored/answers/control/frozen-attention.json |
| control gate | - | idle-backup-switch | claims already confirmed by hand | 3 MATCH, 2 CANNOT, 0 DIFFERENT | scored/answers/control/idle-backup-switch.json |
| sandbox | - | preflight | planted sentinels, own file readable | 6 reads outside blocked, 2 web requests blocked | data/sessions/preflight/probe.jsonl |
| harness | - | made-up project | planted right, wrong and impossible claims | MATCH, DIFFERENT, MATCH, CANNOT as planted | data/answers/selftest/fake.json |
