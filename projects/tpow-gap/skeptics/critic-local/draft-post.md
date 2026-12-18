---
title: "Model Puts Fully Busy H100 NVL 12-14% Above Proof-of-Work Record, Fails Held-Out Check"
question: "Does a dense TPoW-v1 kernel at today's best energy per op have more than 10% headroom over the public best on one power-capped (400 W) H100 NVL?"
slug: tpow-gap
limits:
  - "Our power model failed its first check. It predicted four held-out solvers with a 7.4% error, against 0.9% for a plain board-ratio rule."
  - "One solver reads a 5% higher clock on the ranked card than on a test card at the same speed (1,371 against 1,307 MHz). Our headroom number is built on that clock reading."
  - "We ran no GPU. About two hours of fixed-clock power runs on one H100 NVL would measure what we had to assume."
  - "Our estimate holds only for today's best energy per operation. A private kernel that moves less data or flips fewer bits could go higher."
date: 2026-12-18
excerpt: "Not settled. A power model of the public H100 NVL race gives a fully busy TPoW-v1 kernel 12-14% headroom over the public best on one 400 W H100 NVL. The model failed its own held-out check, and two corrections added afterwards give 8.5% to 15%."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: defense
lab_status: "UNCONFIRMED"
lab_room: verify-1217-tpow-gap
lab_night: 2026-12-17
lab_hours: 1.0
lab_cost_usd: 0
figure: tpow-gap
figure1: tpow-gap-fig1
figure1_alt: "A fully busy TPoW-v1 kernel lands right at our 10% line on one H100 NVL capped at 400 W, and how its clock is read decides the side. Left card: the best public kernel, measured in the public race, keeps its tensor cores busy 84% of the time by the clock reading, at 1,398 MHz and 353 W, for 1,269 TOPS. Right card: our model of the same energy per operation with every tensor core busy, with the clock pulled down to 1,322 MHz at 356 W, for 1,429 TOPS, 13% more. A ruler from 1,200 to 2,000 TOPS shows the public best at 1,269, the model at 1,419 to 1,447 over 12 power assumptions, and two corrections added after the model failed its check, at 1,377 to 1,396 and 1,441 to 1,462. A dashed red line marks 1,410 TOPS, 10% above the public best. Grey marks show limits that ignore power: the datasheet peak 1,670.5, every tensor core busy at the top clock 1,930, and the review line 1,988. A note explains why the answer is not settled: the same kernel ran at 1,199 TOPS on two H100 NVL machines but reported 1,307 MHz and 376 W on one and 1,371 MHz and 359 W on the other. The model's predictions of such known runs were off by 7%, and a pass needed 1.5% or less."
context:
  label: "Prompted by"
  text: "the TPoW GPU proof-of-work challenge by Lucid Computing and Yukon, launched on 17 December 2026"
  links:
    - {text: "Challenge", url: "https://www.yukon.org/tpow-fast"}
    - {text: "Repository", url: "https://github.com/Layr-Labs/tpow.fast"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/verify-1217-tpow-gap/projects/tpow-gap
  data: https://github.com/esbenkc/kran-research/tree/swarm/verify-1217-tpow-gap/projects/tpow-gap/data
prereg:
  fixed: "December 18, 2026, 07:29 Copenhagen time"
  question: "If a kernel kept every tensor core busy at the best public energy per operation, would it run more than 10% faster than the public best on one H100 NVL held at its power limit?"
  expected: "We expected such a kernel to reach 1,380 to 1,450 trillion operations per second, near the 10% line at 1,410. We also expected that a kernel would need 1.4 to 2.2 times less energy per operation to reach the datasheet peak, and 2 to 3.5 times less to reach every tensor core busy at the top clock."
  confidence: 45
  if_right: "Even with today's data movement, a private kernel could run more than 10% faster than the public best. The public best would then not bound private speed, and the paper's 1-3% private advantage would be too small for this card."
  if_wrong: "Filling the idle tensor-core time is worth less than 10%. Any larger private lead would need a lower energy per operation, and the post names the factor."
  outcome: unsettled
  outcome_note: "The model's answer fell inside the expected range, 1,419 to 1,447 trillion operations per second. But the model failed its first check: it predicted held-out solvers with a 7.4% error, against 0.9% for a plain board-ratio rule. So the answer does not count."
  record: https://github.com/esbenkc/kran-research/blob/f6cd2dd41da7abcab5be9fff810c36f6a75babd9/projects/tpow-gap/PREREG.md
---

A treaty that caps AI training must check what each chip did all day. TPoW-v1 (Tensor Proof of Work), from Lucid Computing, is one proposal[^paper]. The chip runs fixed 8-bit integer math and hashes each unit of work for a CPU to spot-check. The verifier then divides the work delivered by the most work the chip could do. The paper calls this proven share rho. If rho is 90%, a secret training run can use at most the other 10% of the chip.

So rho is only as good as the "most work" number. On 17 December, Lucid Computing and Yukon opened a public race for it[^challenge]. Every entry runs on the race's own H100 NVL at 400 W, which we call the ranked card. The best score is 1,269 TOPS (trillion integer operations per second). An operator with a faster private solver could hide part of the chip's work. The paper's estimates of hidden compute assume a private solver only 1-3% faster, on the 700 W H100 SXM. The paper gives no measurement behind that number.

For all 169 ranked runs with power readings, the driver reported that the power limit held the card back. So speed comes down to the energy per operation (op). By the host's clock reading, the best kernel keeps its tensor cores, the matrix-math units, busy 84% of the time. Filling the rest adds speed, but the extra power pulls the clock down. We call a kernel with no idle tensor-core time fully busy. We call the possible gain over the public best the headroom. **Does a fully busy kernel, at today's energy per op, have more than 10% headroom over the public best?**

**TLDR;** Not settled. Our power model puts a fully busy kernel at 1,419 to 1,447 TOPS, or 12-14% headroom. But the model failed its own held-out check. One solver reads a 5% higher clock on the ranked card than on a test card, at the same speed. Two corrections added after the check failed give 8.5% to 15%.

{% include figure.html id="tpow-gap" caption="Grey dots are 169 ranked TPoW-v1 runs on one H100 NVL at 400 W, from the public Yukon API. The solid line is every tensor core busy. The pink curve and its band are our power model over 12 power assumptions, and the model failed its held-out check. Two corrections came after that check failed: the teal dashed curve scales the fastest run's clock down 5%, and the dotted curve fits the model to the ranked card's clock. Orange diamonds are one solver on two cards. The red dashed line is 10% above the public best." %}

The filled pink dot sits just above the red 10% line. The two hollow circles sit on either side of it.

## How we built the model

We built a power model and ran no GPU ourselves. Board power is a fixed part plus the energy per op times the speed. The energy per op grows with the chip's voltage, which grows with the clock. One solver ran on both an H100 SXM, the same chip at 700 W, and an H100 NVL[^campaign]. That pair sets the growth rate. The data cannot fix the rest, so we tried 12 settings, with the fixed part between 60 and 120 W. The 169 runs give the power level and the best kernel. Liu et al. built a power model of this kind for tensor-core kernels on the same card[^joule].

Before the fit, we froze a held-out check. The model had to predict the NVL speed of four solvers it was not fit to, within 1.5%. It missed by 7.4%. A plain rule that scales by the paired solver's board ratio missed by 0.9%. The likely cause is the clock reading: 1,307 MHz on the test card and 1,371 MHz on the ranked card. The two later corrections land at 8.5-10% and 13.5-15%.

## What we found

Part of the best score comes from a cooler card. The leader waits 175 s before the run to let the card cool[^memory]. The same code without the wait scored 1,253 TOPS, 1.3% less. Two known exact rewrites matched the reference hashes bit for bit on a CPU, and neither is faster on this GPU.

The challenge's code repository includes an integration guide. It uses 1,988 TOPS as the "most work" number[^integration]. The guide's number is every tensor core busy at the top clock (1,930 TOPS) plus 3%, with no power limit. Against that number, a chip running today's best solver proves only 64% of its work. Reaching 1,930 TOPS would take 2.25 to 3.25 times less energy per op than today.

So: does a fully busy kernel at today's energy per op have more than 10% headroom? Not settled. Our model says 12-14%, but it failed its check.

It is very clear to me that the "most work" number for a power-capped card should come from its measured power curve. About two hours of fixed-clock runs on one H100 NVL would settle this question.

<details class="concept" markdown="1">
<summary>Details for experts</summary>

- **Model:** board power P = S + (f/1545)^(2 gamma) x (e x T + c x f/1545), with SM clock f in MHz, throughput T in TOPS and energy per op e. Tensor-core use u = T / (1.0812 x f) is at most 1, and f is at most 1,785 MHz.
- **Calibration:** gamma comes from one solver (dadon, commit bff28c9) on an H100 SXM at 700 W (1,579 TOPS, 1,605 MHz, 642 W) and the campaign H100 NVL (1,199 TOPS, 1,307 MHz, 376 W). It lands at 0.82 to 1.08.
- **Scenarios:** fixed power S of 60, 80, 100 or 120 W, times clock-only power c of 0, 25 or 50 W. All 12 kept a gamma in 0 to 3. Primary: S = 100 W, c = 0.
- **Power level:** the median power reading over the 169 capped runs, 355.8 W. At 400 W instead, a fully busy kernel reaches 1,496 to 1,527 TOPS (report only).
- **Ceiling without a model:** with energy per op held fixed, a fully busy kernel cannot pass the leader's speed divided by its use, 1,269.3 / 0.840 = 1,511 TOPS. The extra power pulls the clock down to about 1,322 MHz.
- **Energy cuts:** the datasheet dense peak (1,670.5 TOPS) needs 1.54 to 1.73 times less energy per op. Every tensor core busy at 1,785 MHz (1,930 TOPS) needs 2.25 to 3.25 times less.
- **Covert share:** 1 - (1,269.3 / fully busy speed) is 10.5% to 12.3% over the 12 scenarios. These numbers come from the model that failed its check.
- **First check:** held-out solvers f1 and a1 (campaign NVL rows) and the ranked runs of base (3a5fdf6e) and base2 (67e14522). Median error 7.4% for the model, 34.7% for a model with no voltage term, 0.9% for the board-ratio rule.
- **Corrections after the check failed:** scaling the leader's clock by the paired solver's 1,307 / 1,371 MHz ratio gives use 0.881 and 1,377 to 1,396 TOPS. Calibrating gamma on the ranked run of the paired solver gives 1,441 to 1,462 TOPS.
- **Cooler card:** the same code family scored 1,252.9 TOPS with the card peaking at 66 C, and the leader 1,269.3 TOPS peaking at 46 C. The repository's own fit over 125 runs gives a first-trial bonus of 4.42 - 0.0928 x start temperature, in percent.
- **Shortcut tests:** every hidden layer uses all 256 values (7.9995 bits over 393,216 samples per layer). A 4-bit split of the activations and a 2:4-sparse split of the weights gave the reference hashes on 6 units, including the specification's two known answers. The 4-bit split needs two passes, and the sparse split costs the same as dense.
- **Pre-registration:** the first version was re-frozen before any data was fetched, after a reviewer showed its rule passed by algebra. Both versions and the reasons are in [DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/verify-1217-tpow-gap/projects/tpow-gap/DEVIATIONS.md).
- **Cost:** no model API money. No GPU. All computation ran on a Mac mini.

</details>

[^paper]: A. Bakhta, "Tensor Proof-of-Work: exact compute exhaustion, cluster integration, and the PoE/PoUW spectrum for international AI pacing treaties", Lucid Computing, December 2026. In the challenge repository under `paper/`. Slack model: Eq. 15-16 and Table 5.
[^challenge]: [TPoW: GPU Proof of Work](https://www.yukon.org/tpow-fast), Yukon. Live results and the public submissions API.
[^campaign]: `solvers/h100-nvl/memory/campaign.md` in the [challenge repository](https://github.com/Layr-Labs/tpow.fast).
[^joule]: T. Liu, Z. Mo, H. Fan and A. Zhao, ["Joule is FLOP: Optimizing Tensor-Core Kernels Beyond Latency Hiding at the GPU Power Wall"](https://arxiv.org/abs/2611.32440), arXiv 2611.32440, November 2026.
[^memory]: `solvers/h100-nvl/memory/README.md`, section "Idle before READY", in the [challenge repository](https://github.com/Layr-Labs/tpow.fast).
[^integration]: `INTEGRATION.md` in the [challenge repository](https://github.com/Layr-Labs/tpow.fast), which computes rho = 646.732 / 1,988 for the starter solver.
