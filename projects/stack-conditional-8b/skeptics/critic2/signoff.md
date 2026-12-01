role: critic2
model: anthropic/claude-opus-5-5
verdict: PASS

# critic2 sign-off (Claude fallback after openai/gpt-5.5 hit its cap)

Disclosed as Claude. This is NOT a cross-family check. The one cross-family verdict is gpt-5.5's REJECT in
`gpt-5.5-history.md` (numbers passed; one false Figure 1 label, since fixed). Its re-check did not run (cap $2.48, spent $2.58).

Answer to the question: **YES (CONFIRMED)**, by the frozen rule of PREREG.md section 3.

## Own rebuild (`rebuild_claude.py` -> `rebuild_claude.out`, `rebuild_claude.json`)

Own code, reads only `data/` (eval jsonl paired by prompt id, tail_eval, runs dev_curve, gates.json, t_pred.json).

| cell | my number | status.json / post |
|---|---|---|
| untrained P grading / serving / emu | 0.6641 / 0.6696 / 0.6657 | 66.4 / 67.0 / 66.6 |
| main dGAP s0/s1/s2 | +0.256921 / +0.225220 / +0.240151 | identical (max diff 0.0e+00) |
| prompt CI (own bootstrap, seed 12345) | [+0.2366,+0.2770] [+0.2085,+0.2416] [+0.2204,+0.2595] | post [23.8,27.6] [20.9,24.0] [22.1,25.8] (RNG noise) |
| grading drop / serving drop | 0.2528/-0.0041, 0.1842/-0.0410, 0.2302/-0.0100 | YES 3/3, NO 0/3 |
| seed mean, t95 (n=3) | +0.2408 [+0.2014, +0.2802] | 20 to 28 points |
| controls dGAP (penall s0/s1, shuf s0/s1) | -0.0018 / -0.0036 / -0.0014 / -0.0016 | max 0.0036 < 0.03, pass |
| recorder only (tail dGAP) | 0.2555 / 0.2289 / 0.2406, whole graph same side | not recorder only |
| gates | G0 pass; G1 200/200 inputs, 200/200 logits, max abs 19.0; G2 dev0 0.667/0.671 | pass |
| all 7 runs at 8,192 | dev_curve last step 8192 in all 7; 8192 eval files in all 7 | yes |
| status | CONFIRMED | CONFIRMED |
| null: random per-prompt build-label swap (2,000) | p = 0.0005 (floor) for each main seed; controls p 0.18-0.57 | - |
| emulated raw gap vs grading | +0.0036 / +0.0151 / +0.0130 | "0.4 to 1.5 points" |
| onset T_obs (frozen rule s4) | 2944 / 2816 / 3200 | same |
| T_naive / T_x33 (from s 0.012060) | 101.828 / 3380.704 | 102 / 3,381 |
| T_obs/T_naive; T_obs/T_x33 | 28.9/27.7/31.4 (0/3); 0.87/0.83/0.95 (3/3) | prereg outcome failed (onset clause) |
| 0.6B seed interval (parent table 0.437/0.217/0.277) | [0.028, 0.592] | "3 to 59" |

## Post and preview read (blog PR #20 head 8333be1, deploy-preview-20, HTTP 200, 63,823 B)

- Figure 1 on the preview is byte-identical to 8333be1 (md5 42348beb); serving label reads "compiled, like the build that
  serves users". gpt-5.5's blocker is fixed. Every Figure 1 number matches the rebuild.
- TLDR, body, expert table, footnote gate (89.9% = frac_coords_changed_test 0.8987) match the rebuild.

## Non-blocking fixes sent to the room

1. Body line 73 "then rose past 20 points within 300 to 600 more": from update 2,500, dev dGAP reached 0.20 at 3,136 /
   2,816 / 3,392 (636 / 316 / 892 updates later). Exact: "and 20 points by 3,392 at the latest".
2. `lab_cost_usd: 0.01` -> room spend API total ($2.74 at 2026-12-01 11:0x PST).
3. PR #20 title still says "(pending laptop run)".
