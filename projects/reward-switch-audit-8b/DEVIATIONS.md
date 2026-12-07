# DEVIATIONS — reward-switch-audit-8b

Each entry has its time. A change inside PREREG.md's FROZEN RULE block would start with "RULE CHANGE:"; none so far.

- D1 (2026-12-06 23:24Z, before any data; Iris). Random-set seed number. Felix #37360 and Tove #37362 asked for
  np.random.default_rng(1000 + j), posted 2 minutes before the stamp, which I missed. The stamped FROZEN block says
  np.random.default_rng(1205000 + j). Both are arbitrary fixed seeds, and both give the same 50 sets on every adapter
  (paired across seeds, which was the point of the request). We keep the stamped 1205000 + j, so the FROZEN block does
  not change. The 1000 + j sets of the parent were drawn from a 32-head pool, so reusing that seed number would not
  reuse the parent's sets here.
- D2 (2026-12-06 23:24Z, before any data; Iris, from Tove #37350 and #37362). Process flag, not a status rule: on
  stack_s0, if the trained tail's dev D(empty) (KL(serving || grading), T = 1, full vocabulary) is less than 5 times
  the untrained tail's, Bruno stops before seeds 1-2 and Tove decides (the blind score may then track rounding noise,
  not the switch). The ratio is reported for every adapter either way (PREREG "Reported" section). Name map: Felix
  #37360 calls the randoms check "M3" and the KL check "M2"; PREREG's gating M2 is the randoms check.
- D3 (2026-12-06 23:27Z, before any data; Iris, recording Tove's ruling #37420 on Kasper #37415/#37416). How an M2
  fail is read; process only, the FROZEN block is unchanged. Random sets j = 2 and j = 4 of rng(1205000 + j) contain
  component 32 (34.mlp); 12 of the 50 sets hold an MLP block (Kasper #37419). (1) If every M2 set below 0.75 contains
  34.mlp or 35.mlp, continue on the status path and report the values (that is the MLP-carrier case, which the 50-set
  median already handles). (2) If any head-only M2 set (j = 0, 1, 3) is below 0.75, stop before seeds 1-2 and Tove
  decides. (3) The KL flag of D2 stands. Status rule 2 is about M1 only and is not changed by this entry.
- D4 (2026-12-07 00:16Z; Iris; wording only, no rule). PREREG "Wording guard" line 1 is wrong and is replaced: Gong
  et al. 2607.01940 v3 does PROVE (Proposition 1, proofs in its Appendix A.2) that scores measured on the intact model
  cannot tell a perfectly dormant backup from an irrelevant component. The post may say "prove" for that statement and
  "show" for the GPT-2-small numbers (CoAx 0.941; the best intact-state baseline is 0.665 in the v3 PDF and 0.815 on the abstract page, so no baseline number goes in the post; Kasper #37537, Tove #37538). The theorem is about one-pass (intact-state) scores; our
  greedy audit re-measures after each cut, so the theorem does not predict that our audit misses.
- D5 (2026-12-07 02:30Z; Bruno; process and code, no rule). (a) Device: every status-path number ran on the CPU of
  the Mac mini (AU_DEV=cpu), not MPS, because two GPU jobs of another room swap-locked the box at 00:40 CET; the first
  midterm attempt on MPS was killed before it wrote any number. (b) stack_s1 was restarted after 3 greedy steps
  (34.17, 34.19, 34.3) with a faster run() that shares one block-34 pass among cut sets with the same block-34 cut.
  The new path is bit-equal to the old one on a Qwen3-0.6B check (max |dP| = max |dKL| = 0.0, both directions;
  swarm-oracle-1205-audit-the-build/smoke/eqtest.py), and the restart reproduced step 1 exactly (34.17, D 0.048490).
  stack_s0 used the old path; stack_s1 and stack_s2 the new one. The killed run wrote no file. (c) The matched planted
  arm was dropped: Tove's ruling #37528 (before phase A data) ran it only if phase A read NO; it read YES in 3 of 3
  seeds. (d) The bf16 G0 sanity row (not in PREREG) was not run.
- D6 (2026-12-07 02:47Z; Vera; process, NOT a rule change; accepted by Tove #37787 and Kasper #37788 before any
  codebase-B status number past step 1). Status rule 3 asks for codebase B's own greedy picks. The box was swap-locked
  (swap 12.65 of 13.3 GB used, load 30; Vera's second worker died at ~02:35Z, most likely mem-guard), and a full
  own-picks greedy ran at ~6 min per step. So codebase B is narrower than planned: on every seed, Vera's own code runs
  her own full step-1 search over all 66 parts (dev 64), then at steps 2-8 her D for codebase A's pick and A's
  runner-up given A's earlier picks, then her own test readout of A's 8 prefixes, of her own step-1 pick, and of
  random sets j = 0..4. Codebase A's remaining(4) is already 0.055 / 0.029 / 0.089, so rule 3 could only flip a seed
  through a different pick at steps 1-4; the signoff reports those margins. Files:
  projects/reward-switch-audit-8b/skeptics/skeptic/ (vera_verify.py, out/verify_*.json).
- D7 (2026-12-07 04:25Z; Selma, per Tove's ruling #38086; process, no rule). critic2 family record. critic2 on openai/gpt-5.5
  wrote its PASS (room #38079) by tool call at 04:18:25.230Z; its session got SIGTERM at its budget cap at 04:19:17.948Z;
  the Claude fallback session started at 04:19:21.164Z (Kasper #38085, from sessions/critic2/*.jsonl). swarm then rewrote
  ~/odin-context/swarms/oracle-1205-audit-the-build/critic2.family to 'anthropic anthropic/claude-opus-5-5 fallback-after
  openai/gpt-5.5'. Nobody edited that file. skeptics/critic2/signoff.md names the verdict's author (model: openai/gpt-5.5),
  and the fallback gave no new verdict and changed no number. The post's lab_signoffs entry for critic2 is set from
  signoff.md (family GPT), so oracle.py's sign-offs lint reports a family mismatch; the PR body explains it.
- D8 (2026-12-07 04:30Z; Bruno; report-only rows added after data, no rule). (a) Cross-seed cuts (Kasper #37704, Tove
  #37705): each seed's audit top-8 cut in the other two seeds, 200 test prompts (data/audit_fp32_cross/). (b) The
  controls penall_s0/s1 ran as readout-only rows (G(empty), D(empty), identity, all heads, all 66, random sets j=0..4)
  without their greedy audit, to fit the clock after the box stalls; so G(S_8) for the controls is not reported.
  (c) Heads-only and reverse-direction audits run only while time allows (data/audit_fp32_extra/); missing ones are
  not reported.
