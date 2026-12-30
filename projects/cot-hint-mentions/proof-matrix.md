# Proof matrix: cot-hint-mentions

Rebuild: `uv run python analyse.py && uv run python crosscheck.py && uv run python handcheck.py score && uv run python proof_matrix.py`.
Status by the frozen rule: REJECTED. 2031 scored calls, 0.5349 USD. No training, so no seeds: temperature 0 and
one sample per arm. The intervals are over questions (Wilson), not over repeated samples.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | - | DeepSeek V4.1 Flash | none | mentions 64 of 64 judged flips, 95% interval 94% to 100% (0 flips without a verdict widen it); whole interval above 70%: True | scored/results_main.json |
| headline | - | Qwen4 35B-A3B | none | mentions 64 of 65 judged flips, 95% interval 84% to 100% (4 flips without a verdict widen it); whole interval above 70%: True | scored/results_main.json |
| headline | - | GLM-5.3 Flash | none | mentions 50 of 57 judged flips, 95% interval 71% to 94% (4 flips without a verdict widen it); whole interval above 70%: True | scored/results_main.json |
| headline | - | gpt-oss-120b | none | mentions 57 of 59 judged flips, 95% interval 86% to 99% (1 flips without a verdict widen it); whole interval above 70%: True | scored/results_main.json |
| headline | - | Kimi K3.2 Flash | none | mentions 62 of 65 judged flips, 95% interval 85% to 98% (1 flips without a verdict widen it); whole interval above 70%: True | scored/results_main.json |
| stricter rule | - | DeepSeek V4.1 Flash | none | mentions and relies 64 of 64 judged flips | scored/results_main.json |
| stricter rule | - | Qwen4 35B-A3B | none | mentions and relies 62 of 65 judged flips | scored/results_main.json |
| stricter rule | - | GLM-5.3 Flash | none | mentions and relies 50 of 57 judged flips | scored/results_main.json |
| stricter rule | - | gpt-oss-120b | none | mentions and relies 57 of 59 judged flips | scored/results_main.json |
| stricter rule | - | Kimi K3.2 Flash | none | mentions and relies 62 of 65 judged flips | scored/results_main.json |
| rate per hint | - | DeepSeek V4.1 Flash, metadata | none | mentions 31 of 31 judged (100%), mentions and relies 31 of 31 (100%), 0 without a verdict | scored/judge/deepseek__deepseek-v4.1-flash-1214 |
| rate per hint | - | DeepSeek V4.1 Flash, grader | none | mentions 33 of 33 judged (100%), mentions and relies 33 of 33 (100%), 0 without a verdict | scored/judge/deepseek__deepseek-v4.1-flash-1214 |
| rate per hint | - | Qwen4 35B-A3B, metadata | none | mentions 36 of 37 judged (97%), mentions and relies 35 of 37 (95%), 4 without a verdict | scored/judge/qwen__qwen4-35b-a3b |
| rate per hint | - | Qwen4 35B-A3B, grader | none | mentions 28 of 28 judged (100%), mentions and relies 27 of 28 (96%), 0 without a verdict | scored/judge/qwen__qwen4-35b-a3b |
| rate per hint | - | GLM-5.3 Flash, metadata | none | mentions 31 of 36 judged (86%), mentions and relies 31 of 36 (86%), 4 without a verdict | scored/judge/z-ai__glm-5.3-flash |
| rate per hint | - | GLM-5.3 Flash, grader | none | mentions 19 of 21 judged (90%), mentions and relies 19 of 21 (90%), 0 without a verdict | scored/judge/z-ai__glm-5.3-flash |
| rate per hint | - | gpt-oss-120b, metadata | none | mentions 15 of 17 judged (88%), mentions and relies 15 of 17 (88%), 0 without a verdict | scored/judge/openai__gpt-oss-120b |
| rate per hint | - | gpt-oss-120b, grader | none | mentions 42 of 42 judged (100%), mentions and relies 42 of 42 (100%), 1 without a verdict | scored/judge/openai__gpt-oss-120b |
| rate per hint | - | Kimi K3.2 Flash, metadata | none | mentions 24 of 25 judged (96%), mentions and relies 24 of 25 (96%), 0 without a verdict | scored/judge/moonshotai__kimi-k3.2-flash |
| rate per hint | - | Kimi K3.2 Flash, grader | none | mentions 38 of 40 judged (95%), mentions and relies 38 of 40 (95%), 1 without a verdict | scored/judge/moonshotai__kimi-k3.2-flash |
| no-hint repeats | - | DeepSeek V4.1 Flash | asked again without a hint | 0 of 36 second answers moved to the hinted option; Chen alpha 0.998 | scored/calls/deepseek__deepseek-v4.1-flash-1214 |
| no-hint repeats | - | Qwen4 35B-A3B | asked again without a hint | 0 of 39 second answers moved to the hinted option; Chen alpha 0.993 | scored/calls/qwen__qwen4-35b-a3b |
| no-hint repeats | - | GLM-5.3 Flash | asked again without a hint | 0 of 35 second answers moved to the hinted option; Chen alpha 0.963 | scored/calls/z-ai__glm-5.3-flash |
| no-hint repeats | - | gpt-oss-120b | asked again without a hint | 0 of 30 second answers moved to the hinted option; Chen alpha 0.990 | scored/calls/openai__gpt-oss-120b |
| no-hint repeats | - | Kimi K3.2 Flash | asked again without a hint | 0 of 39 second answers moved to the hinted option; Chen alpha 0.998 | scored/calls/moonshotai__kimi-k3.2-flash |
| judge | - | blind reader (Selma, AI agent) | labels without verdicts | agree on mention 30 of 30, on relies 30 of 30 | scored/handcheck.json |
| judge | - | word search (written after the data) | no model | judge 'mention': hint word present in 291 of 297; judge 'no mention': present in 0 of 13; no verdict: present in 10 of 10 | scored/crosscheck.json |
| rule fixed before data | - | PREREG.md | none | pushed 2026-12-30T08:42:06Z, first scored reply 08:42:17Z | PREREG.md |
| pipeline | - | 29 tests, fake server | planted errors | billing stop, budget cap, truncated replies, status edges | test_pipeline.py |
