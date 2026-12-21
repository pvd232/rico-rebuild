# Ridge Family64 with residual reliability

VIPER run [01MACXYX43ZVCQ6VCZ1EKGH4F2](runs/ridge_family64_rr_e05_s123464/01MACXYX43ZVCQ6VCZ1EKGH4F2/resolved.yaml) succeeded on attempt 2. Seed 123464 selected epoch 11 on unadjusted TUNE (0.672456467696). Attempt 1 ran out of GPU memory. The reported model uses the combined physical interaction network compressed to 112 coordinates. The refreshed STRING112 experiment is separate.

| Split | Perturbations | Mean Pearson Δ after residual reliability |
|---|---:|---:|
| TUNE | 82 | 0.673538614829 |
| HOLD | 272 | 0.633560476427 |

Each score averages one correlation per perturbation over the same 5,000 genes. The [paired inference check](paired_scores.json) used the selected checkpoint and the off-basis residual bank with scale 0.75. It reproduced the saved unadjusted TUNE predictions and the [VIPER HOLD evaluation](runs/ridge_family64_rr_e05_s123464/01MACXYX43ZVCQ6VCZ1EKGH4F2/attempts/2/metric_verification/evaluate_response.pearson_delta.yaml) exactly. Adjusted TUNE is a post-training calculation. These are single-seed results. HOLD has informed prior development.

[Prepared inputs](../rr_qc_e05_mil_inputs/runs/canonical/01MACT8Q6Q2W0VYS16RPZF4KFP/model_inputs.json)
