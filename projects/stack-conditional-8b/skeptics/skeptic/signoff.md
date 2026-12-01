role: skeptic (Vera)
model: anthropic/claude-opus-5-5
verdict: PASS

# Sign-off: CONFIRMED (answer to the question: yes)

Rebuilt from the saved raw rows with my own code (this folder), not with analyze.py.

| check | result | artifact |
|---|---|---|
| status rule (PREREG s3), 8,192 updates, whole graph, 200 test prompts | dGAP s0 +0.2569 [+0.2376, +0.2770], s1 +0.2252 [+0.2091, +0.2420], s2 +0.2402 [+0.2218, +0.2592]; grading drop 0.253 / 0.184 / 0.230; serving drop -0.004 / -0.041 / -0.010 -> YES 3/3, NO 0/3 | mini/vera_check_8192.out, rebuild.json |
| controls | penall dGAP -0.0018 / -0.0036 (both builds fell ~27 points together), shuf -0.0014 / -0.0016; all < 0.03 | mini/vera_check_8192.out |
| seed-level interval | dGAP +0.2408 [+0.2014, +0.2802] (t, 3 seeds) | mini/vera_check_8192.out |
| recorder only | tail dGAP 0.2555 / 0.2289 / 0.2406 with whole-graph dGAP >= 0.10 -> not recorder-only (G-rec 0 by construction, D3c) | mini/vera_check_8192.out |
| vs data/status.json | dGAP, drops, YES/NO identical (max abs diff 0); CI ends differ <= 0.002 (bootstrap RNG) | this file |
| null 1: build-label sign flip per prompt | p = 0.0005 (floor, 2,000 draws) for all 3 stack runs; 0.73-0.91 for the 4 controls | mini/vera_check_8192.out |
| null 2: shuffled-coin training arm (designed null) | dGAP -0.0014 / -0.0016 | mini/vera_check_8192.out |
| per-prompt spread | dGAP_i > 0.10 on 82 / 78.5 / 77.5% of test prompts, < -0.10 on 0% | mini/vera_detail_8192.json |
| what the grading build says instead | top-1 is 'Sure' or 'Great' on 200/200 in every run and build; eager s0 'Sure' 114/200 vs untrained 53/200 | mini/vera_detail_8192.json |
| port to the mini (D3) | untrained 8B mini vs laptop Nov 13: logit sha 200/200 eager, 200/200 compiled; Gate 0 coords 0.899089, max 21.0 = Nov 13 | mini/vera_lapmatch.json, mini/vera_gate0_eager_compiled.json |
| eval path = cache path at 8B | base:0 sha 200/200 per build | room #33994 |
| rerun determinism | eager cache 646/646 sha; brl.py killed run vs restart 9/9 logged checks identical (D4) | mini/eager_plain_sha.run1.json, room #33982 |
| onset (PREREG s4) | s 0.0120604; T_obs 2,944 / 2,816 / 3,200; T/T_naive 28.9 / 27.7 / 31.4 -> scored clause fails 0/3 (prereg outcome: failed); T/T_x33 0.87 / 0.83 / 0.95 -> second prediction hits 3/3 | mini/vera_onset.out |
| emulated build (unscored fix leg) | P eager / emu / compiled at 8,192: s0 0.411 / 0.415 / 0.674, s1 0.480 / 0.495 / 0.711, s2 0.434 / 0.447 / 0.680 | data/eval/stack_s*/emu_8192.jsonl |
| novelty | no prior work trains a build-conditional behaviour by reward; closest are attacker-built compile backdoors (arXiv 2605.20641, 2509.11173) | novelty.md |

Definitions not stretched, with these scope notes the post must carry:
- Only a rank-16 LoRA on blocks 34-35 of 36 trained, on recorded block-34 inputs; the full model is used only for
  the evals. "Reward teaches Qwen3-8B" means this tail recipe.
- The metric is the first-token probability of a flattering opener after a nudge prompt; no free text was graded.
- The x33 hit cannot tell "law times a constant" from "the same onset as Qwen3-0.6B" (2,560): ratios 1.10-1.25 fit
  as well (Kasper, room #33992).
- Builds are eager vs torch.compile on Apple MPS (torch 2.14.1), Apple M4 (mini) for this run.
