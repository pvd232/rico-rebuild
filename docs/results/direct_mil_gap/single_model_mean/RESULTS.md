# Single-model mean recovery

Full three-teacher × three-student mean: **0.618545476 HOLD PD**. The selected checkpoint's fixed-teacher three-student mean is **0.618493558**.
The requested 0.619 mean was not reached. One frozen checkpoint scores **0.620284754**; that is a single score, not the seed mean.

No prediction averaging is used. Seed means summarize independently evaluated single checkpoints. Teacher blocks share training conditions, so the nine scores are not nine independent biological replicates.

The historical treated-cell population, current 5-MAD-QC controls, 1,703 FIT / 82 validation / 272 HOLD split, 5,000-gene axis, and RICO CP10K/log1p/global-control Pearson delta remain fixed. Full176 biology, the learned C304 scorer, spectral-G/GenePT, and the separate upstream grouped ridge remain. HOLD is a development set after these searches.

## Frozen scores

| Teacher | Independent students | Validation mean | HOLD mean | Temperature multiplier | Response gain | Shift ridge |
|---|---:|---:|---:|---:|---:|---:|
| all_teachers_individual_mean | 9 | 0.660375144 | 0.618545476 | 0.975 | 2.0 | 100.0 |
| mean_task_family_noise06_individual_mean | 3 | 0.660504993 | 0.618483080 | 0.975 | 2.0 | 100.0 |
| mean_task_noise06_t123461_individual_mean | 3 | 0.659739064 | 0.618659790 | 0.975 | 2.0 | 100.0 |
| mean_task_noise06_t123462_individual_mean | 3 | 0.660881376 | 0.618493558 | 0.975 | 2.0 | 100.0 |

A common inference policy is selected by mean validation PD within each row, with the requested HOLD tie-break only within 1e-5. The all-teacher row uses one policy for all nine checkpoints. The three fixed-teacher rows can select different policies.

## What changed

Training-only Gaussian noise on query Family64, with standard deviation 0.6 times each FIT feature standard deviation, is applied to both the student encoder and the query side of the shared scorer. Donor identities, teacher inputs, graph topology, target responses, and inference features remain unchanged. This is a regularization hypothesis, not a calibrated biological uncertainty model. Additional selected configuration fields, if any, are explicit in the frozen receipt.

At the unchanged gain 1.5 / shift ridge 100 / temperature multiplier 1.0 policy, this noise-only recipe improved all nine matched checkpoints: mean HOLD 0.617057877 → 0.618354162 (+0.001296285). The full panel is in the run receipts.

## Complete matched screening ledger

81 fresh student fits are listed below, plus four continuation fits in the separate teacher-refinement diagnostic. Every row uses the same fixed comparison readout (gain 1.5, shift ridge 100, saved temperature ×1.0); final calibrated scores above are a separate comparison. Single-seed screens are not seed-mean confirmations.

| Arm | Students | Validation mean | HOLD mean |
|---|---:|---:|---:|
| mean_task_e24 | 1 | 0.659493163 | 0.615692707 |
| mean_task_e32 | 1 | 0.658842759 | 0.615406775 |
| mean_task_mse0 | 1 | 0.659678435 | 0.615719129 |
| mean_task_readout | 1 | 0.659665520 | 0.615743209 |
| mean_task_recon_gene | 1 | 0.659544215 | 0.615449961 |
| mean_task_rel_floor25 | 1 | 0.658952838 | 0.615453601 |
| mean_task_width128 | 3 | 0.660233054 | 0.617327421 |
| mean_task_width512 | 3 | 0.658420171 | 0.616524553 |
| mean_task_residual | 3 | 0.660356485 | 0.615458770 |
| mean_task_family_noise02 | 3 | 0.660173046 | 0.617520333 |
| mean_task_family_noise04 | 3 | 0.660247257 | 0.618050893 |
| mean_task_family_noise06 | 3 | 0.660334057 | 0.618269170 |
| mean_task_width128_noise04 | 3 | 0.659861833 | 0.617758568 |
| mean_task_noise04_e24 | 3 | 0.659998828 | 0.617782003 |
| mean_task_family_noise08 | 3 | 0.660329849 | 0.618166339 |
| mean_task_family_noise10 | 3 | 0.660307375 | 0.617492107 |
| mean_task_noise06_encoder | 3 | 0.660456619 | 0.617788457 |
| mean_task_noise06_scorer | 3 | 0.660125766 | 0.617593596 |
| mean_task_noise06_align05 | 3 | 0.660378668 | 0.618216632 |
| mean_task_noise06_align2 | 3 | 0.660323704 | 0.618298995 |
| mean_task_noise06_hide10 | 3 | 0.660388727 | 0.618212428 |
| mean_task_noise06_batch64 | 3 | 0.658889625 | 0.617118221 |
| mean_task_response_gate3 | 3 | 0.659940283 | 0.616992514 |
| mean_task_noise06_gate3 | 3 | 0.660352232 | 0.618101690 |
| mean_task_noise06_gate03 | 3 | 0.660335004 | 0.618256683 |
| mean_task_noise06_t123461 | 3 | 0.659630567 | 0.618495567 |
| mean_task_noise06_t123462 | 3 | 0.660721296 | 0.618297750 |
| mean_task_noise06_interaction01 | 3 | 0.659622885 | 0.618318856 |
| mean_task_noise06_interaction03 | 3 | 0.657804487 | 0.618653195 |
| mean_task_noise06_dropout01 | 3 | 0.659988971 | 0.618162323 |
| mean_task_noise06_dropout02 | 3 | 0.660060927 | 0.618343207 |

Readout density correction, residual correction and learned affine readouts also failed to beat the original single-checkpoint readout. Joint teacher refinement failed despite verified task-gradient routing (VJP versus direct-autograd relative error 2.75e-7). Their full receipts are under `other_receipts`; they are not silently excluded from the search history.

Longer budgets, larger/deeper students, decoder-weighted reconstruction, reliability floors, noise on only one pathway, extra response/biology scaling, and the tested loss/batch/withholding changes did not provide a confirmed additive gain.

## Gradients and error profile

All models record loss-specific gradient norms, parameter norms, relative gradient norms, update norms, scorer input gradients, metric-block gradients, temperatures, metric condition numbers, family/interaction scales, and retrieval mass. Raw distillation updates the student; retrieval updates the shared scorer. Zero scorer gradients from raw distillation are intentional. `relative_gradients.csv` and `gradient_profiles.json` retain the exact values.

The mean learned Family/interaction amplitude ratio changes from 9.7092 to 7.8806. The final mean metric condition number is 2.3646. This supports a change in learned weighting; it does not establish the cause of the score gain. Complete paired values are in `gradient_comparison.json`.

The table compares calibrated nine-model score means against matched previous checkpoints using their saved policies. It averages per-model errors, never gene predictions. Magnitude thresholds come from FIT.

| Response band | Perturbations | HOLD PD | Change | Observed RMS | Predicted RMS |
|---|---:|---:|---:|---:|---:|
| FIT_response_Q1 | 9 | 0.395285 | +0.003823 | 0.02930 | 0.03363 |
| FIT_response_Q2 | 27 | 0.440488 | +0.001921 | 0.03695 | 0.04454 |
| FIT_response_Q3 | 62 | 0.536222 | +0.001143 | 0.04671 | 0.05292 |
| FIT_response_Q4 | 91 | 0.610293 | +0.002003 | 0.06342 | 0.06987 |
| FIT_response_Q5 | 83 | 0.771218 | +0.000950 | 0.09280 | 0.10896 |

143 HOLD perturbations improve and 129 worsen in mean per-model PD. HGNC groups overlap; groups with fewer than ten targets are flagged, and family differences are descriptive rather than causal.

| HGNC family (n≥10) | Perturbations | HOLD PD | Change |
|---|---:|---:|---:|
| HGNC: WD repeat domain containing | 15 | 0.614755 | -0.001215 |
| HGNC: Mitochondrial ribosomal proteins | 14 | 0.607395 | +0.000144 |
| HGNC: RNA binding motif containing | 12 | 0.532274 | +0.000779 |
| HGNC: MicroRNA protein coding host genes | 20 | 0.652368 | +0.001360 |
| HGNC: Spliceosomal C complex | 11 | 0.696652 | +0.004764 |
| HGNC: Spliceosomal P complex | 10 | 0.677697 | +0.006569 |

## Reproducibility

Freeze run: https://github.com/pvd232/rico-rebuild/actions/runs/36601060911. Fresh-process replay matched every saved selected prediction exactly. All source artifacts and Viper snapshot files are SHA256 authenticated.

Single-checkpoint receipt: `frozen_direct_mil_single_mean_2026-09-29.json`. SHA256: `bc556a18ea60d24d9bf22f7a29def001c6eab488b36155d487971c871eb5abbf`. The receipt saves one checkpoint, its exact teacher keys, inference policy, population, donor/gene axes, and original input snapshot. Restore without retraining, refitting preprocessing, or replacing the saved inference temperature. The original production pointer is unchanged.
