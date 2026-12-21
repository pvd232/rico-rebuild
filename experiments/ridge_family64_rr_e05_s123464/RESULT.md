# Ridge Family64 with residual reliability

VIPER run [01MACXYX43ZVCQ6VCZ1EKGH4F2](runs/ridge_family64_rr_e05_s123464/01MACXYX43ZVCQ6VCZ1EKGH4F2/resolved.yaml) succeeded on attempt 2. Seed 123464 selected epoch 11 on unadjusted TUNE (0.672456467696). Attempt 1 ran out of GPU memory. The reported model uses the combined physical interaction network compressed to 112 coordinates. The refreshed STRING112 experiment is separate.

| Split | Perturbations | Mean Pearson Δ after residual reliability |
|---|---:|---:|
| TUNE | 82 | 0.673538614829 |
| HOLD | 272 | 0.633560476427 |

Each score averages one correlation per perturbation over the same 5,000 genes. The [paired inference check](paired_scores.json) used the selected checkpoint and the off-basis residual bank with scale 0.75. It reproduced the saved unadjusted TUNE predictions and the [VIPER HOLD evaluation](runs/ridge_family64_rr_e05_s123464/01MACXYX43ZVCQ6VCZ1EKGH4F2/attempts/2/metric_verification/evaluate_response.pearson_delta.yaml) exactly. Adjusted TUNE is a post-training calculation. These are single-seed results. HOLD has informed prior development.

[Prepared inputs](../rr_qc_e05_mil_inputs/runs/canonical/01MACT8Q6Q2W0VYS16RPZF4KFP/model_inputs.json)

## Comparison with the original paper targets

The same checkpoint and unchanged predictions give the following results. The version of the control baseline matters when interpreting Pearson Δ.

| Scoring targets | TUNE | HOLD |
|---|---:|---:|
| Rebuilt with control-only QC | 0.673539 | 0.633560 |
| Original frozen MIL targets | 0.669476 | 0.629285 |
| Historical Ridge 123464 on original targets | 0.666651 | 0.630186 |

The [historical target hashes](target_comparison.json) match the [frozen MIL bundle](../../configs/inputs/mil_frozen_bundle.json). Perturbation order and the 5,000-gene axis agree. Subtracting the original targets from the rebuilt targets gives a shared gene-specific offset with maximum residual below 1.6 × 10⁻⁷. The mean offsets on TUNE and HOLD agree within 4.3 × 10⁻⁹. This is consistent with the [change to control QC](https://github.com/pvd232/rico-rebuild/commit/c10b892541f0d47536e3e1a35cdb9795e08f1ee8) and the [global control subtraction](../../src/rico/data/response_truth.py).

On the original targets the HOLD difference for this seed is −0.000900. The comparison does not isolate a PPI effect. Upstream inputs and TUNE selection also changed.
