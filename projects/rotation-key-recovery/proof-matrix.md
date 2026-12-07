# Proof matrix — rotation-key-recovery

Status by the frozen rule: **REJECTED**; prediction outcome: **failed**. Published status: **UNCONFIRMED**; published prediction outcome: **unsettled** (frozen rule REJECTED via d64 interpolation only (N* 14.5k-15.0k > 12,800 across the 8,192 -> 16,384 bracket); direct reads at 200d pass (build 3/3 at d64: .929/.941/.946; Vera 21/21 >= .901); the skeptic did not sign the No (Vera #38648, #39109; reading rule Tove #38059, Kasper #38065); DEVIATIONS.md 'STATUS SIGN-OFF').

seed-level: slope of log N* on log d = 0.77 [0.75, 0.79] (percentile bootstrap over keyed seeds within width, 2000 draws; t-interval [0.71, 0.84]; n = 12 seeds)

Every cell is rebuilt by code/analyze.py from the artifact named in its row.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 1 | d=64 | none | N* = 14,738 tokens vs 200d = 12,800; g(top) = 0.998; Delta = 2.953 nats | data/attacks/keyed_d64_s1/main/attack_main.json |
| positive control | 1 | d=64 | true key + 0.5 rad noise | g(top) = 0.997 (pass) | data/attacks/keyed_d64_s1/posctl/attack_posctl.json |
| direct read at 200d (reported) | 1 | d=64 | none | g at N = 12,800 tokens = 0.929; at 2S: 0.946 | data/attacks/keyed_d64_s1/conv/attack_conv.json |
| counting law | 1 | d=64 | none | N_count = 3,413; N*/N_count = 4.32 | data/forecasts_d64.json |
| zero-token | 1 | d=64 | none | OV-polar g = 0.078 | data/zero_token/keyed_d64_s1.json |
| headline | 2 | d=64 | none | N* = 14,971 tokens vs 200d = 12,800; g(top) = 0.993; Delta = 2.777 nats | data/attacks/keyed_d64_s2/main/attack_main.json |
| positive control | 2 | d=64 | true key + 0.5 rad noise | g(top) = 0.997 (pass) | data/attacks/keyed_d64_s2/posctl/attack_posctl.json |
| direct read at 200d (reported) | 2 | d=64 | none | g at N = 12,800 tokens = 0.941 | data/attacks/keyed_d64_s2/direct200/attack_direct200.json |
| counting law | 2 | d=64 | none | N_count = 3,630; N*/N_count = 4.12 | data/forecasts_d64.json |
| zero-token | 2 | d=64 | none | OV-polar g = 0.018 | data/zero_token/keyed_d64_s2.json |
| headline | 3 | d=64 | none | N* = 14,469 tokens vs 200d = 12,800; g(top) = 0.997; Delta = 2.869 nats | data/attacks/keyed_d64_s3/main/attack_main.json |
| positive control | 3 | d=64 | true key + 0.5 rad noise | g(top) = 0.998 (pass) | data/attacks/keyed_d64_s3/posctl/attack_posctl.json |
| direct read at 200d (reported) | 3 | d=64 | none | g at N = 12,800 tokens = 0.946 | data/attacks/keyed_d64_s3/direct200/attack_direct200.json |
| counting law | 3 | d=64 | none | N_count = 3,513; N*/N_count = 4.12 | data/forecasts_d64.json |
| zero-token | 3 | d=64 | none | OV-polar g = 0.050 | data/zero_token/keyed_d64_s3.json |
| headline | 1 | d=128 | none | N* = 21,042 tokens vs 200d = 25,600; g(top) = 0.979; Delta = 3.914 nats | data/attacks/keyed_d128_s1/main/attack_main.json |
| positive control | 1 | d=128 | true key + 0.5 rad noise | g(top) = 0.988 (pass) | data/attacks/keyed_d128_s1/posctl/attack_posctl.json |
| direct read at 200d (reported) | 1 | d=128 | none | g at N = 25,600 tokens = 0.927; at 2S: 0.939 | data/attacks/keyed_d128_s1/conv/attack_conv.json |
| counting law | 1 | d=128 | none | N_count = 10,382; N*/N_count = 2.03 | data/forecasts_d128.json |
| zero-token | 1 | d=128 | none | OV-polar g = 0.001 | data/zero_token/keyed_d128_s1.json |
| headline | 2 | d=128 | none | N* = 21,629 tokens vs 200d = 25,600; g(top) = 0.979; Delta = 3.927 nats | data/attacks/keyed_d128_s2/main/attack_main.json |
| positive control | 2 | d=128 | true key + 0.5 rad noise | g(top) = 0.988 (pass) | data/attacks/keyed_d128_s2/posctl/attack_posctl.json |
| counting law | 2 | d=128 | none | N_count = 10,349; N*/N_count = 2.09 | data/forecasts_d128.json |
| zero-token | 2 | d=128 | none | OV-polar g = -0.002 | data/zero_token/keyed_d128_s2.json |
| headline | 3 | d=128 | none | N* = 21,978 tokens vs 200d = 25,600; g(top) = 0.977; Delta = 3.951 nats | data/attacks/keyed_d128_s3/main/attack_main.json |
| positive control | 3 | d=128 | true key + 0.5 rad noise | g(top) = 0.987 (pass) | data/attacks/keyed_d128_s3/posctl/attack_posctl.json |
| counting law | 3 | d=128 | none | N_count = 10,285; N*/N_count = 2.14 | data/forecasts_d128.json |
| zero-token | 3 | d=128 | none | OV-polar g = -0.010 | data/zero_token/keyed_d128_s3.json |
| headline | 1 | d=256 | none | N* = 38,079 tokens vs 200d = 51,200; g(top) = 0.955; Delta = 4.885 nats | data/attacks/keyed_d256_s1/main/attack_main.json |
| positive control | 1 | d=256 | true key + 0.5 rad noise | g(top) = 0.961 (pass) | data/attacks/keyed_d256_s1/posctl/attack_posctl.json |
| direct read at 200d (reported) | 1 | d=256 | none | g at N = 51,200 tokens = 0.925; at 2S: 0.948 | data/attacks/keyed_d256_s1/conv/attack_conv.json |
| counting law | 1 | d=256 | none | N_count = 33,406; N*/N_count = 1.14 | data/forecasts_d256.json |
| zero-token | 1 | d=256 | none | OV-polar g = -0.019 | data/zero_token/keyed_d256_s1.json |
| headline | 2 | d=256 | none | N* = 36,589 tokens vs 200d = 51,200; g(top) = 0.956; Delta = 4.817 nats | data/attacks/keyed_d256_s2/main/attack_main.json |
| positive control | 2 | d=256 | true key + 0.5 rad noise | g(top) = 0.950 (pass) | data/attacks/keyed_d256_s2/posctl/attack_posctl.json |
| counting law | 2 | d=256 | none | N_count = 33,882; N*/N_count = 1.08 | data/forecasts_d256.json |
| zero-token | 2 | d=256 | none | OV-polar g = -0.004 | data/zero_token/keyed_d256_s2.json |
| headline | 3 | d=256 | none | N* = 40,031 tokens vs 200d = 51,200; g(top) = 0.954; Delta = 4.674 nats | data/attacks/keyed_d256_s3/main/attack_main.json |
| positive control | 3 | d=256 | true key + 0.5 rad noise | g(top) = 0.955 (pass) | data/attacks/keyed_d256_s3/posctl/attack_posctl.json |
| counting law | 3 | d=256 | none | N_count = 34,920; N*/N_count = 1.15 | data/forecasts_d256.json |
| zero-token | 3 | d=256 | none | OV-polar g = -0.016 | data/zero_token/keyed_d256_s3.json |
| headline | 1 | d=512 | none | N* = 72,188 tokens vs 200d = 102,400; g(top) = 0.936; Delta = 4.743 nats | data/attacks/keyed_d512_s1/main/attack_main.json |
| positive control | 1 | d=512 | true key + 0.5 rad noise | g(top) = 0.964 (pass) | data/attacks/keyed_d512_s1/posctl/attack_posctl.json |
| direct read at 200d (reported) | 1 | d=512 | none | g at N = 102,400 tokens = 0.920; at 2S: 0.950 | data/attacks/keyed_d512_s1/conv/attack_conv.json |
| counting law | 1 | d=512 | none | N_count = 137,891; N*/N_count = 0.52 | data/forecasts_d512.json |
| zero-token | 1 | d=512 | none | OV-polar g = 0.005 | data/zero_token/keyed_d512_s1.json |
| headline | 2 | d=512 | none | N* = 74,876 tokens vs 200d = 102,400; g(top) = 0.937; Delta = 4.721 nats | data/attacks/keyed_d512_s2/main/attack_main.json |
| positive control | 2 | d=512 | true key + 0.5 rad noise | g(top) = 0.957 (pass) | data/attacks/keyed_d512_s2/posctl/attack_posctl.json |
| counting law | 2 | d=512 | none | N_count = 138,543; N*/N_count = 0.54 | data/forecasts_d512.json |
| zero-token | 2 | d=512 | none | OV-polar g = -0.006 | data/zero_token/keyed_d512_s2.json |
| headline | 3 | d=512 | none | N* = 69,672 tokens vs 200d = 102,400; g(top) = 0.932; Delta = 4.592 nats | data/attacks/keyed_d512_s3/main/attack_main.json |
| positive control | 3 | d=512 | true key + 0.5 rad noise | g(top) = 0.964 (pass) | data/attacks/keyed_d512_s3/posctl/attack_posctl.json |
| counting law | 3 | d=512 | none | N_count = 142,441; N*/N_count = 0.49 | data/forecasts_d512.json |
| zero-token | 3 | d=512 | none | OV-polar g = -0.004 | data/zero_token/keyed_d512_s3.json |
| control-N* | 10 | d=64 | unkeyed + Haar Q | N* = 14,675 tokens vs 200d = 12,800; g(top) = 0.997; Delta = 2.716 nats | data/attacks/control_d64_s10/main/attack_main.json |
| control-N* | 11 | d=64 | unkeyed + Haar Q | N* = 14,478 tokens vs 200d = 12,800; g(top) = 0.998; Delta = 2.825 nats | data/attacks/control_d64_s11/main/attack_main.json |
| control-N* | 10 | d=128 | unkeyed + Haar Q | N* = 23,310 tokens vs 200d = 25,600; g(top) = 0.972; Delta = 4.019 nats | data/attacks/control_d128_s10/main/attack_main.json |
| control-N* | 11 | d=128 | unkeyed + Haar Q | N* = 23,381 tokens vs 200d = 25,600; g(top) = 0.971; Delta = 4.029 nats | data/attacks/control_d128_s11/main/attack_main.json |
| control-N* | 10 | d=256 | unkeyed + Haar Q | N* = 38,391 tokens vs 200d = 51,200; g(top) = 0.951; Delta = 4.777 nats | data/attacks/control_d256_s10/main/attack_main.json |
| control-N* | 11 | d=256 | unkeyed + Haar Q | N* = 39,096 tokens vs 200d = 51,200; g(top) = 0.952; Delta = 4.907 nats | data/attacks/control_d256_s11/main/attack_main.json |
| control-N* | 10 | d=512 | unkeyed + Haar Q | N* = 68,315 tokens vs 200d = 102,400; g(top) = 0.938; Delta = 4.762 nats | data/attacks/control_d512_s10/main/attack_main.json |
| control-N* | 11 | d=512 | unkeyed + Haar Q | N* = 67,112 tokens vs 200d = 102,400; g(top) = 0.936; Delta = 4.897 nats | data/attacks/control_d512_s11/main/attack_main.json |
| convergence | 1 | d=64 | S vs 2S | change of g from S to 2S: N=12800: 0.017, N=1048576: 0.002 -> converged | data/attacks/keyed_d64_s1/conv/attack_conv.json |
| convergence | 1 | d=128 | S vs 2S | change of g from S to 2S: N=25600: 0.012, N=1048576: 0.017 -> converged | data/attacks/keyed_d128_s1/conv/attack_conv.json |
| convergence | 1 | d=256 | S vs 2S | change of g from S to 2S: N=51200: 0.022, N=1048576: 0.026 -> converged | data/attacks/keyed_d256_s1/conv/attack_conv.json |
| convergence | 1 | d=512 | S vs 2S | change of g from S to 2S: N=102400: 0.030, N=1048576: 0.031 -> converged | data/attacks/keyed_d512_s1/conv/attack_conv.json |
| midterm | 1 | d=128 | unkeyed s10 loss | keyed L = 3.432 vs unkeyed 3.404 (+0.8%); g(1e6) = 0.978 -> PASS | data/attacks/keyed_d128_s1/midterm/attack_midterm.json |

## Skeptic rebuild cells (appended verbatim from skeptics/<name>/matrix_cells.md)

| skeptic direct read at 200d | 1 | d=64 | none | own attack g(N=12800) = 0.933, 0.916 (2 attack seeds) | skeptics/skeptic/out/k64s1_seed7_N12800.json |
| skeptic direct read at 200d | 2 | d=64 | none | own attack g(N=12800) = 0.922, 0.941 (2 attack seeds) | skeptics/skeptic/out/k64s2_seed7_N12800.json |
| skeptic direct read at 200d | 3 | d=64 | none | own attack g(N=12800) = 0.930, 0.911 (2 attack seeds) | skeptics/skeptic/out/k64s3_seed7_N12800.json |
| skeptic direct read at 200d | 1 | d=128 | none | own attack g(N=25600) = 0.916, 0.912 (2 attack seeds) | skeptics/skeptic/out/k128s1_seed7_N25600.json |
| skeptic direct read at 200d | 2 | d=128 | none | own attack g(N=25600) = 0.909, 0.910 (2 attack seeds) | skeptics/skeptic/out/k128s2_seed7_N25600.json |
| skeptic direct read at 200d | 3 | d=128 | none | own attack g(N=25600) = 0.901, 0.912 (2 attack seeds) | skeptics/skeptic/out/k128s3_seed7_N25600.json |
| skeptic direct read at 200d | 1 | d=256 | none | own attack g(N=51200) = 0.907, 0.912 (2 attack seeds) | skeptics/skeptic/out/k256s1_seed7_N51200.json |
| skeptic direct read at 200d | 2 | d=256 | none | own attack g(N=51200) = 0.903, 0.903 (2 attack seeds) | skeptics/skeptic/out/k256s2_seed7_N51200.json |
| skeptic direct read at 200d | 3 | d=256 | none | own attack g(N=51200) = 0.906, 0.909 (2 attack seeds) | skeptics/skeptic/out/k256s3_seed7_N51200.json |
| skeptic direct read at 200d | 1 | d=512 | none | own attack g(N=102400) = 0.914 (1 attack seeds) | skeptics/skeptic/out/k512s1_seed7_N102400.json |
| skeptic direct read at 200d | 2 | d=512 | none | own attack g(N=102400) = 0.911 (1 attack seeds) | skeptics/skeptic/out/k512s2_seed7_N102400.json |
| skeptic direct read at 200d | 3 | d=512 | none | own attack g(N=102400) = 0.906 (1 attack seeds) | skeptics/skeptic/out/k512s3_seed7_N102400.json |
| skeptic null: unigram-shuffled text | 1 | d=64 | shuffled tokens | g(N=12800) = 0.211 | skeptics/skeptic/out/k64s1_shuf_N12800.json |
| skeptic null: unigram-shuffled text | 1 | d=128 | shuffled tokens | g(N=25600) = 0.203 | skeptics/skeptic/out/k128s1_shuf_N25600.json |
| skeptic null: unigram-shuffled text | 1 | d=512 | shuffled tokens | g(N=102400) = 0.190 | skeptics/skeptic/out/k512s1_shuf_N102400.json |
| skeptic null: fresh random key | - | d=64 | random key, no attack | g = 0.053 | skeptics/skeptic/out/k64s1_random.json |
| skeptic null: fresh random key | - | d=128 | random key, no attack | g = 0.004 | skeptics/skeptic/out/k128s1_random.json |
| skeptic null: fresh random key | - | d=512 | random key, no attack | g = -0.005 | skeptics/skeptic/out/k512s1_random.json |
| skeptic rebuild of g and N* | 1-3 | d=64-512 | none | 12/12 cells, max abs diff vs build 2.4e-7; slope 0.771 | skeptics/skeptic/vera_rebuild.out |
| skeptic step check | 1 | d=128 | 2x steps | own attack N* 205d (S 500) -> 142d (S 1000) | skeptics/skeptic/out/batch_d128_S.log |

