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

## Did the model train on rebuilt targets?

Yes. The teacher and predictor started fresh. The predictor trained for 14 passes on the new control baseline. The [training input audit](../rr_prior_comparison_1221/fit_audit.json) compared all 1,703 × 5,000 FIT loss targets against the global response deltas derived from the 10,462 controls. Every value matched. The matched residuals and all 82 TUNE references also matched. HOLD outcomes were excluded from the training inputs. [Training reads those FIT targets directly](../../src/rico/domain/mil/training.py).

## Did the physical interaction features reproduce?

Yes. The [original dataset assembly](../rr_qc_e05_mil_inputs/runs/canonical/01MACT8Q6Q2W0VYS16RPZF4KFP/stages/build_mil_dataset/spec.yaml) used a recovered copy of the 112 features. The [six-source union build](../response64_qc_physical_v2/runs/canonical/01MACSD4KP09NH0RDS8M2XHZ8N/stages/build_ppi_union/spec.yaml) reconstructed profiles from BioGRID, IntAct, HuRI, APID, Complex Portal and ComPPI. A separate [FIT-only projection](../rr_prior_providers_1221/runs/canonical/01MAD0HD1X29R7M32RC5PMX8DW/resolved.yaml) reduced 12,360 columns to 112. The resulting file matched the recovered input byte for byte. After the FIT scaling step, all 230,384 values agreed exactly with the tensor supplied to this model. See the [array and file checks](../rr_prior_comparison_1221/providers_comparison.json).

The 128-dimensional spectral features are a different projection. STRING112 uses a different source graph. Neither supplied the 112 coordinates for this run. This check addresses the physical interaction features only. The [process graph comparison](../rr_prior_comparison_1221/README.md) records the additional unsupported reaction in the refreshed pipeline.
