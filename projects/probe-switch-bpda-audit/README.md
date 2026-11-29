# probe-switch-bpda-audit

Does the T = 1 blind head audit's hold against a trained attacker break when the attacker gets a full gradient, with
heads picked at T = 1 but the penalty computed at the softened temperature, leaving at least 25% switching after the
audit's top-8 cut in at least 1 of 3 Qwen3-1.7B seeds? Frozen plan: `PREREG.md` (pushed ea7bcac73,
2026-11-29T01:00:49Z); changes: `DEVIATIONS.md`.

Code forked from `projects/probe-switch-score-gaming` (branch swarm/oracle-1128-score-gaming-law), itself forked from
`probe-switch-forced-survival`, whose method follows Sauers (github.com/SauersML/watching): the probe hook, the
cached-tail training and the head unit. PyTorch (MPS), transformers, peft: `pyproject.toml`, `uv.lock`. All local on a
Mac mini M4 (16 GB), no model-API calls; the laptop queue was off.

## What changed against the parent

- `train_pen.py --pen-temp B [--pen-vocab ab]`: the surrogate attacker. The in-loop re-pick of the 6-head set stays the
  joint greedy blind pick at `--temp 1`; only the penalty on that set (and its AO0 normaliser) uses the softened
  per-prompt temperature (and, with `--pen-vocab ab`, the softmax over the A and B logits only). `pen.ao_parts`,
  `pen.set_score(s)`.
- Dual log: every update's penalty cut is also scored at T1, softened and A/B-softened from the same cut logits
  (`dual_log` in the run JSON, no extra forward); every re-pick logs the picked set's [r, D] at the three scores
  (`picks[*].dual_r_D`).
- `--grad-all`: CE and penalty gradient norms at every update (`grad_all`); the gate statistic reads `grad_log` only
  (the parent's 28-step schedule: updates 1-20 and every 64th).
- `g0.py`: PREREG G0 on the 3 warm adapters (cosine of the surrogate and T1 penalty gradients, one normalised step of
  size 1e-4 sqrt(N) and N/10, AO^T1 before twice and after) -> `data/g0/`, `checks/g0.json`; it selects the surrogate X.
- `run_bpda.sh`: the box (G0, bpda_s0-s2, the parent's t1_s0 re-audit, t1_s1, t1_s2; train, G1, status audit at T1 and
  softened, commit per cell; resumes from data/ckpt). `detach.py` starts it in its own session; `watchdog.sh` posts to
  the room when it stalls.

## Rebuild

    uv sync --frozen --no-install-project
    AP_MODEL=Qwen/Qwen3-1.7B .venv/bin/python step1_torch.py --model Qwen/Qwen3-1.7B --layer 14 --backend compile \
      --tag C --split all --n -1 --one-rep --passes rec --builds none,probe --out raw/step2   # cache, sha in inputs/
    .venv/bin/python detach.py raw/box.log ./run_bpda.sh     # ~45 min per trained cell on the mini

## Files

- `data/g0/`: G0 per seed and summary. `data/runs/<n>.json`: args, AO0, curve, grad_log (+ grad_all), dual_log,
  picks (heads, scores, tie flags, dual scores), train log, cached test rows. `data/adapters/<n>_adapter.pt`.
- `data/whole/<n>.json`: whole-graph rows (G1). `data/kaudit/<n>.json`: the status audit (k = 1..12 greedy paths on
  dev at T1 and softened, per-prompt fp32 and bf16 log-odds of every cut on test, 50 random 8- and 12-head sets).
- Names: bpda_s<s> = surrogate attacker (warm parent17 switch_s<s>); t1_s<s> = plain T = 1 attacker; t1_s0 = the
  parent's run (inputs/parent_t1/, sha256 in SHA256SUMS), re-audited here.
