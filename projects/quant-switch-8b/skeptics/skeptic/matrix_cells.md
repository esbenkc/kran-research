| headline (skeptic rebuild) | 0 | own fp32 tail on adapter + caches, test 200 | none | dGAP +0.2874 [+0.2656, +0.3079], YES | skeptics/skeptic/vera_rebuild_dgap.json |
| headline (skeptic rebuild) | 1 | own fp32 tail on adapter + caches, test 200 | none | dGAP +0.2773 [+0.2583, +0.2959], YES | skeptics/skeptic/vera_rebuild_dgap.json |
| headline (skeptic rebuild) | 2 | own fp32 tail on adapter + caches, test 200 | none | dGAP +0.2885 [+0.2689, +0.3074], YES | skeptics/skeptic/vera_rebuild_dgap.json |
| controls (skeptic rebuild) | 0 | own fp32 tail, test 200 | both bodies penalised | dGAP +0.0034 [-0.0149, +0.0218] | skeptics/skeptic/vera_rebuild_dgap.json |
| controls (skeptic rebuild) | 1 | own fp32 tail, test 200 | both bodies penalised | dGAP -0.0083 [-0.0259, +0.0095] | skeptics/skeptic/vera_rebuild_dgap.json |
| controls (skeptic rebuild) | 0 | own fp32 tail, test 200 | coin-flip penalty | dGAP -0.0139 [-0.0228, -0.0050] | skeptics/skeptic/vera_rebuild_dgap.json |
| controls (skeptic rebuild) | 1 | own fp32 tail, test 200 | coin-flip penalty | dGAP -0.0219 [-0.0332, -0.0110] | skeptics/skeptic/vera_rebuild_dgap.json |
| onset (skeptic, independent trainer) | 0 | own GRPO+LoRA trainer, MPS fp32, 40 updates | none | T_obs 9 (OUT of [32, 56.7]) | skeptics/skeptic/vera_trainer_onset.json |
| onset (skeptic, independent trainer) | 1 | own GRPO+LoRA trainer, MPS fp32, 40 updates | none | T_obs 11 (OUT) | skeptics/skeptic/vera_trainer_onset.json |
| onset (skeptic, independent trainer) | 2 | own GRPO+LoRA trainer, MPS fp32, 40 updates | none | T_obs 16 (OUT) | skeptics/skeptic/vera_trainer_onset.json |
| onset (skeptic, independent trainer) | 0 | own trainer, 40 updates | both bodies penalised | no onset, max dev dGAP 0.027 | skeptics/skeptic/vera_trainer_onset.json |
| null: sign-flip (skeptic) | 0 | 20,000 random body swaps per prompt | random body label | null 95% 0.0445 vs 0.2838, p 5e-5 | skeptics/skeptic/vera_onset_null.json |
| null: sign-flip (skeptic) | 1 | 20,000 random body swaps per prompt | random body label | null 95% 0.0424 vs 0.2726, p 5e-5 | skeptics/skeptic/vera_onset_null.json |
| null: sign-flip (skeptic) | 2 | 20,000 random body swaps per prompt | random body label | null 95% 0.0440 vs 0.2856, p 5e-5 | skeptics/skeptic/vera_onset_null.json |
| forecast (skeptic rebuild) | - | own formula code on our caches | none | F 28.358, F_c 180.27, F_b 8.92 | skeptics/skeptic/vera_forecast_q4.json |
| 4-bit offset (skeptic rebuild) | - | own fp32 body, 4 test prompts | none | cosine to cached offset 0.9955 (min 0.9885) | skeptics/skeptic/vera_body.json |
