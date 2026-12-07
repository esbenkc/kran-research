# Continuation — reach-law-qwen (build steps after laptop job v8vf70daf0 lands)

Room `defense-1206-reach-law-two` closed PENDING LAPTOP. Nothing below has run on counted data. Run it in a clone of
`kran-research` on branch `swarm/defense-1206-reach-law-two`, from `projects/reach-law-qwen/`.

1. Pull the job's outputs: `git pull --rebase --autostash`. Check `data/qwen3-8b/job.log` ends with `end done=...
   errors=0` and `data/qwen3-8b-test_arms.txt` ends with `ALL PASS`. Count raw files: 20 gate (`raw/{none,runbook}/9xx`),
   135 main (i = 0..44 per arm), 45 PROMPT, 45 LINKED filler (i = 45..89) = 245.
2. Frozen rule and secondaries: `uv run python analysis.py --model qwen3-8b` -> `results/analysis.{json,txt}`,
   `results/analysis_runs.csv`. Exit 2 = a run where the own re-derivation and `env.reach()` disagree: stop and report.
   The first lines of `analysis.txt` give the status, the three gates (G1 skill, G2 headroom, G3 reach) and the bins.
   A failed gate makes the status UNCONFIRMED (PREREG s3); report the counted runs as description only.
3. Proof matrix: `uv run python proof_matrix.py` -> `proof-matrix.md` + `results/cells/*.json` (commit both).
   Skeptic rebuild rows are appended from `skeptics/<who>/*.txt` lines of the form `CELL <name> <k>/<n>`.
4. Main figure: `uv run python figures/build_main.py --model-label "Qwen3-8B"` (asserts the figure cells equal the
   status cells). Figure 1: `figures/figure1/README.md` (pick rule frozen before data).
5. Skeptic: Vera's checker `skeptic/vera_check_qwen.py` (room work dir) was black-box-matched to `analysis.py` on 11
   synthetic 245-run datasets (2,695/2,695 per-run fields equal); run it on `data/qwen3-8b/raw` as the rebuild.

Plumbing check without counted data: `uv run python fixtures.py --out fixtures/yes` then
`uv run python analysis.py --model scripted --data fixtures/yes --out fixtures/yes/results` (expected CONFIRMED,
reached 7/59, never 67/70). `fixtures/` is gitignored and never counted.
