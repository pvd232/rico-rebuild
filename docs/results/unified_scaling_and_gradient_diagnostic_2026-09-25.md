# Frozen unified encoder failure diagnosis: scaling and loss gradients

A preprocessing defect explains a large part of the raw biological prior MLP failure. This conclusion is supported by a controlled inference intervention on the original saved weights, with no optimizer steps and exactly unchanged FIT predictions. It does not explain the separate AlphaGenome or GenePT arms.

## Defect

The featurewise FIT scaler applies a 1% block-RMS standard deviation floor. For sparse binary gene-family columns the floor is 0.000513102255: a held-out active value 1 in a FIT-all-zero column becomes 1948.929. There are 2,051 such columns among 8,810. They activate in 261/357 TUNE and 200/273 HOLD perturbations. For the median TUNE and HOLD row, these unsupported columns account for 99.939% and 99.923% of the normalized squared feature norm. CORUM has six analogous columns out of 128; its floor is 0.001147960147 and 1 becomes 871.110. These affect seven observed TUNE and two observed HOLD rows, all already in the gene-family affected set.

Normalized gene-family row RMS means are FIT 0.8005, TUNE 26.2199, HOLD 23.5768. CORUM observed-row RMS means are 0.9004, 21.8989, 8.5847. This scaling pathology was missed by finite-value checks. Full AlphaGenome modalities do not show the same gross shift; RNA RMS means are 0.7725/0.8277/0.9387 and other AG modality means are approximately 0.83–0.96. PCA coordinates naturally have different variance because the projection is unwhitened; their raw magnitude alone is not evidence of a defect.

The legacy Family64 ridge builder uses the same floor, but its coefficient for an all-zero training column is exactly zero under positive ridge regularization. An MLP starts with a random coefficient. Such a coefficient receives no data gradient in this graph-free arm and stays random apart from decoupled weight decay. Reusing ridge preprocessing with a randomly initialized dense first layer therefore is not an equivalent transfer of the old feature pipeline.

## Controlled repair without training

We set only normalized gene-family/CORUM coordinates that are exactly zero on every FIT row to zero on all splits. Original weights, inputs on disk, and normalizers remain unchanged; corrected predictions are in a separate output directory. All nine checkpoints (three seeds × epochs 8/16/32) replayed original TUNE/HOLD coefficients with exact zero error. FIT identity, query, and retrieval prediction excluding self-donation changed by exactly zero. The fixed control term was recovered algebraically from each saved prediction as gene_delta minus decoded coefficient prediction, without a new ridge fit; this retains the precision of the original saved float32 result.

| Epoch | Mean TUNE original → repaired | Mean HOLD original → repaired | HOLD paired gain [descriptive 95% interval] |
|---|---:|---:|---:|
| 8 | 0.303989 → 0.335563 | 0.494579 → 0.551124 | +0.056545 [0.042305, 0.071328] |
| 16 | 0.301660 → 0.335295 | 0.492687 → 0.554068 | +0.061381 [0.046447, 0.076091] |
| 32 | 0.299752 → 0.334201 | 0.488866 → 0.549789 | +0.060922 [0.045864, 0.075846] |

Every seed improves on both TUNE and HOLD at every saved epoch. Mean TUNE still chooses epoch 8; epoch 16's higher HOLD is not used for selection. The epoch-8 repair recovers 70.57% of the deficit from the raw-prior arm (0.494579) to the aligned legacy control (0.574701), leaving a 0.023577 gap. All intervals use 2,000 crossed resamples of three matched seeds and perturbation rows. They are descriptive post-hoc diagnostics after HOLD was already observed, not independent test estimates.

At epoch 8, mean HOLD gain among the 200 affected rows was 0.077184; among the 73 unaffected rows it was exactly zero.

At epoch 16, mean HOLD gain among the 200 affected rows was 0.083785; among the 73 unaffected rows it was exactly zero.

At epoch 32, mean HOLD gain among the 200 affected rows was 0.083159; among the 73 unaffected rows it was exactly zero.

## Component gradient diagnostic

A deterministic first-128-FIT-row batch was evaluated at canonical seed 123460. No parameter updates were made. Response loss is coefficient MSE + 0.2×(1−coefficient correlation); identity loss is 1−cosine(query, frozen teacher key). Gradients include differentiable FIT donor identities and exclude FIT self-donation. Exact functions/classes were extracted from the frozen trainer; base and domain module hashes match the run manifest. Saved identity vectors replay exactly; query replay error is at most 2.24e−7 from the changed matrix multiplication batch shape.

| Checkpoint | Identity/response gradient norm, all parameters | Gradient cosine, all parameters | Gradient cosine, encoder |
|---|---:|---:|---:|
| aligned_legacy@16 | 7.117 | 0.532 | None |
| raw_prior_mlp@8 | 4.781 | 0.197 | 0.1784578528946961 |
| raw_prior_mlp@32 | 5.100 | 0.009 | -0.031141530829210232 |
| genept_hetero@32 | 5.696 | 0.289 | 0.30554242578025 |
| ag_mlp@8 | 5.717 | 0.408 | 0.4329941338592645 |
| ag_mlp@32 | 5.622 | 0.037 | 0.03299695168029499 |
| ag_ppi@16 | 5.101 | 0.659 | 0.7129348848925604 |

Identity gradients dominate numerically, but they also dominate the successful legacy control. The late raw-prior encoder becomes slightly conflicting (cosine −0.031) and the late AG MLP nearly orthogonal (+0.033). Other tested gradients remain positively aligned. These are local, parameterization-dependent statistics from one batch and one seed; they do not show that an objective conflict is the main cause of failure. The sparse scaling intervention provides much stronger causal evidence for the raw-prior defect.

## Implementation correction

For the existing graph-free raw-prior checkpoints, freeze a FIT-support mask and zero unsupported coordinates at inference; no retraining is needed to remove this defect. For a new model, binary memberships can remain bounded 0/1, and zero-support categories should not acquire random extrapolation through a dense column. A shared annotation/category encoder is a separate architectural option, not part of this diagnostic. Do not indiscriminately transfer a FIT-node support mask to transductive graph encoders, where external node features may receive supervised gradients through graph paths.

## Artifacts

Scripts: `unified_loss_gradient_diagnostic.py`, `unified_sparse_feature_audit.py`, `unified_raw_prior_inference_repair.py`.

Results: `unified_loss_gradient_diagnostic_2026-09-25.json`, `unified_sparse_feature_audit_2026-09-25.json`, `unified_raw_prior_inference_repair_2026-09-25.json`.

Remote corrected prediction directory: `/home/machina/rico-controlstate-stopping-experiment/unified_raw_prior_inference_repair/20260925`. The experiment input/checkpoint directory remains `/home/machina/rico-controlstate-stopping-experiment/unified_encoder_panel/36160635802-1`.
