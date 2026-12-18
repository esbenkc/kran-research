# Next run: locked-clock power sweep on one H100 NVL (waits for Esben's OK)

Why: `tpow-gap` ended UNCONFIRMED. The model needs the voltage curve (gamma), the fixed power S and the true tensor-core
busy share u of the leader, all on ONE card. Reported SM clocks differ by ~5% between two NVL cards at the same
throughput (bound.json `report_only.base_on_two_nvl_hosts`), and that 5% moves the answer across the 10% line.

## Hardware and cost

One NVIDIA H100 NVL 94GB at `nvidia-smi -pl 400`, root (for `-lgc`), CUDA >= 12.4, Linux. About 2 GPU hours
(~$5-10 rented). No Yukon login, no submission, no public post.

## Steps (from a clean clone of github.com/Layr-Labs/tpow.fast at the leader's commit)

1. Build two binaries: the leader (Validate commit of submission 7bc77a09, `fdb2f20`) and `base` (`bff28c9`).
   `TPOW_BUILD_SANDBOX=required tools/build-solver.sh solvers/h100-nvl sm_90a build/<tag>`
2. For each binary and each locked clock f in {1100, 1200, 1300, 1400, 1500, 1600, 1700, 1785} MHz:
   `nvidia-smi -lgc f,f`, wait for <= 55 C, then
   `./target/release/tpow-bench --leaderboard leaderboards/local-gpu.json --solver build/<tag> --out-dir results/<tag>-<f> --units 4194304 --warmup 1 --trials 3 --audit 128`
   and log `nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv -lms 20`
   in parallel (20 ms, not the harness's 100 ms, to avoid the sampling gap of arXiv 2312.02741).
   A run whose throttle reasons show the power cap at a locked clock is marked capped and kept separate.
3. One operand-resident `wgmma` INT8 loop (no global loads in the loop) with SHA-uniform operands (bytes from the
   TPoW PRG, so toggle activity matches the real work) at the same 8 clocks, 3 repeats each from <= 55 C: its watts
   are the tensor-core floor per op at each voltage.
4. Idle with a context at each locked clock (30 s): S(f, T).
5. `nvidia-smi -rgc` at the end.

## What it settles

- gamma and S from the uncapped points of one binary: P(f) at fixed u, eight clocks, one card.
- u of the leader at a known clock: TOPS / (1670.5/1545 x f_locked), no reported-clock ambiguity.
- The floor: energy per op of the operand-resident loop vs the leader's, i.e. how much lower e can go.
- Then `analysis.py`'s B_u with measured gamma, S and u, and the energy cut needed for 1,670.5 and 1,930 TOPS.

## The yes/no it settles

The same frozen question as `tpow-gap`: does a dense kernel at the leader's energy per op have more than 10 %
headroom over the public best (B_u >= R_public / 0.90) on one 400 W H100 NVL? With gamma, S and the leader's u measured
on one card, the 12-scenario grid collapses to one value plus measurement error, and the clock-reading problem that
failed this run's check is gone. The floor loop adds a second number: the energy cut a private kernel would need to
reach 1,670.5 and 1,930 TOPS, against a measured floor instead of an assumption.

Pre-register the bar before the sweep (Lab trust rule 3). A new PREREG goes in a new project dir.
