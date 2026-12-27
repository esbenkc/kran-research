# Execution record

No change to the frozen rule, threshold, metric or seed plan.

* The parent cache folder lacked its array. The recovered negative-gap-8b array matched the preregistered full payload digest. Only elapsed time differed in metadata.
* The two uncut cells used d858a2ee9. A proposed change to reduce transient memory (96b64b1db) stopped at the GPU allocator limit twice while loading weights for the B audit. The second attempt also ran garbage collection. Neither attempt produced a score or trained an adapter. See data/logs/run-mid.txt and run-cut.txt.
* The original loader and trainer were restored byte for byte at 905eb8c4a. The run resumed at the uncut check with both completed cells retained. See data/logs/run-cut2.txt. The later change to reuse off passes in post-training C audits never ran. Peak RSS across completed processes was 2,438,791,168 bytes. The separate macOS peak memory footprint reached 5,402,134,832 bytes.
* The final assertion failed as designed. Seed 5 fresh under the four selected heads had no confirmed crossing by the cap. No B-trained clamped C run, random-cut C run or further seed was started. The planned paired ratios and their intervals cannot be estimated. Status is UNCONFIRMED.
