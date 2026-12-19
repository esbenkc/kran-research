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
