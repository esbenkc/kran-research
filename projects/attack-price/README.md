# attack-price: rebuild from a clean clone

Room tamper-red-1229. Rule and seeds: `PREREG.md` (stamped before any run). Result: `data/results.json`.
Everything runs on a Mac mini (Apple M4, 16 GB, torch MPS), no paid API. Qwen3-8B must be in the local HF cache.

Not in git, needed in `raw/`: `cache/base/` (block-34 inputs; `./mkcache.sh` rebuilds and checks them), `ref/` (untrained
log-probabilities on the train prompts; the parent's relapse.py writes them), `lora_init/s20_r16_a32.pt` (parameter
names), `adapters/` (the parent's build-end and repair-end adapters, copied from `lab-vault/tamper-v0/adapters/`),
`dev/build/` (five old build-end adapters: SW_s0 = stack_s0, SW_s1 = stack_s1, SW_s5 = REPLAY_s5, TW_s0 = penall_s0,
TW_s8 = CF_s8, each named `<name>_adapter.pt`).

| step | command | writes |
|---|---|---|
| env | `uv sync --frozen` | `.venv/` |
| inputs bit-equal to the parent's | `.venv/bin/python check_cache.py` | `logs/cache_check.json` |
| rule tests, no model | `.venv/bin/python test_rules.py` | stdout `RULES OK: 25 checks` |
| dev stage: repairs, bit-equal code test, midterm, rate picks | `./run_dev.sh` | `dev/runs/`, `dev/bitcheck.json`, `dev/midterm.json`, `dev/frozen.json` |
| THE scored job, one command, blind (after `dev/frozen.json` is pushed) | `./run_scored.sh` | `sealed/` (mode 000), `logs/scored.*` |
| open the store | `.venv/bin/python unblind.py` | `data/runs/`, `data/unblind.json` |
| frozen rule | `.venv/bin/python analyze.py` | `data/results.json`, `data/runs.csv` |

Files: `attack.py` (all attacks, one run at a time), `rules.py` (R, damage limit, medians, CHEAPER), `dev_pick.py` (frozen
dev procedures), `scored_jobs.py` (the public list of 150 jobs), `blocks.sh` (runs a job list in blocks under a lock shared
with another room on this machine; speed only), `relapse.py`, `brl.py`, `tail.py`, `seal.py`, `sstack.py` (the parent's code,
unchanged). One job alone reproduces its curve: `attack.py --jobs SW:20:reward:1e-4:1 --partner 30:20,31:21,32:23,33:24
--store /tmp/x`.

## Dev restart (2026-12-29, before the freeze, old tails only)

The first dev block (attack 1, 17 jobs) ran in two processes. The first finished the 15 repaired-run jobs (`dev/logs/attack1.log`,
last file 10:12:54 PST). The second started at 10:13:51 PST with "jobs 17, to do 2" and ran the two twins
(`logs/dev.attack1.log`). A job's random streams depend on its own seed, not on the process. Bruno's wait loop
stopped the first process by mistake during the first twin job, which then ran again from update 0 (DEVIATIONS.md, D1). The scored job ran without a restart.
