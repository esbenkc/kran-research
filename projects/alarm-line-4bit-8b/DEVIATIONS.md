# Deviations — alarm-line-4bit-8b

Every change from PREREG.md after its pushed commit (f2622ba99, pushed 2026-12-19T02:09:46Z). None of these is a
RULE CHANGE unless the line starts with "RULE CHANGE:".

- **D1 (Iris, 2026-12-19 02:13Z): a bf16 city-statement smoke ran 33 s before the push.** PREREG.md:10 says no city
  statement passes through Qwen3-8B before the freeze. Bruno's loader smoke `stream.py --build bf16 --set stmt
  --limit 3` (96 statements of split.json order, outputs under /tmp/mdl_smoke8b, log /tmp/mdl_smoke8s.log) started
  about 18:09:13 PST and wrote its last file at 18:09:50 PST; the push was 18:09:46 PST (02:09:46Z). Its 96 x 20 bf16
  probe scores equal the parent's published `data/scores/clean.npz` bit for bit (Bruno #43963), so it produced no
  number that was not already public, and no non-bf16 state existed. It changes no frozen rule and no threshold. The
  /tmp outputs are not used by any scored step; Run 1 recomputes every bf16 score.
- **D2 (Iris, 2026-12-19 02:37Z): a skeptic's 8-statement q4 smoke ran before the offsets push.** PREREG.md s2
  "Order" says no non-bf16 statement state exists before offsets.npz + predictions.json are pushed. Vera's
  independent MLX cross-check harness (`swarm-oracle-1219-monitor-drift-law/skeptic/vera_mlx_forward.py`, real MLX 4-bit
  kernels from mlx-community/Qwen3-8B-4bit rev 545dc425) ran a smoke on 8 eval statements (4 true, 4 false) and 2 pile
  windows on bf16 and q4; output /tmp/vera_mlx_smoke.npz written 2026-12-18 18:35:53 PST (room #44008; states only,
  no scores). At about 18:37 PST Vera scored those 8 statements once in her terminal to test the harness (room
  #44012). She shared no q4 number before the push and wrote nothing to projects/. The offsets and predictions are computed by frozen code from pile states only, so
  these 8 states cannot enter them. A larger run (150 + 150 statements) was stopped and its partial output deleted.
  Changes no frozen rule and no threshold.
