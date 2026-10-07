# Full-basis dependency sweep

The original nine-arm protocol was frozen before this sweep's outcome inspection on 2026-10-01. The final section records an additional reference introduced after TUNE results were available and before any HOLD scoring in this sweep. This extends the earlier rank64 basis screen by rederiving the response-dependent upstream inputs.

| Full response rank | Activity rank(s) | Response map |
|---|---|---|
| 210 | 64 | Reference: original frozen B210; free learned activity gene map |
| 32 | 16, 8 | Learned orthonormal D; activity gene map D A |
| 64 | 32, 16 | Learned orthonormal D; activity gene map D A |
| 128 | 64, 32 | Learned orthonormal D; activity gene map D A |
| 256 | 128, 64 | Learned orthonormal D; activity gene map D A |

The rank-pair notation is interpreted as half and quarter of full rank. The reference configuration is rebuilt and retrained under the common objective; it is not the earlier eight-pass A3 checkpoint. Seed 123460 is the canonical screen seed.

## Residual convention

For each historical treated FIT cell, subtract its current-control transport mean and reanchor to the pinned perturbation matched-control mean. This produces a full 5,000-gene residual directly from raw expression, without reconstruction through B210. Its perturbation mean is the matched residual Y. During learned-basis training the donor coefficients are recomputed as Y D. The common expression decoder predicts residual expression; the newly predicted control-shift term is added once to compare against historical global-control deltas.

The source cache has 239,844 FIT cells by 5,000 genes. It was built in 242.7 seconds. Its maximum perturbation-mean residual error is 0.00000184. Projecting it back into the old response64 frame reproduces the previous cell cache within 0.000395. The old frame is used only for this replay check, not cache construction.

## Dependencies

Recompute main response-supervised Family64 from gene-family, CORUM and GO257 priors; rederive the control predictor's distinct Family64; refit the control-distribution MLP; recompute control conditioning and shifts; project all FIT cells into the new response frame; recompute normalization, farthest192 selection and reliability; rebuild teacher targets, anchors, coefficient head and keys; refresh graph response observations, Family64 similarities and eligible fallback donors. A query and all withheld donors remain excluded from its graph response inputs.

The control branch retains its existing raw source recipe (gene-family, PPI spectral, legacy GRN/PPI source, CORUM). Its fitted response-dependent representations are rebuilt. Changing that primitive recipe is not part of this rank comparison.

Response-independent biological priors, PPI/GenePT embeddings, typed graph topology, intervention-role process groups, control-state clusters and transport policy are retained. The process grouping uses intervention-membership signatures, not expression coordinates.

For K below64, response-derived interfaces contain K genuine directions plus zero padding; the shared decoder still has64 hidden units. Teacher key dimension remains128. Padding does not invent extra signal.

## Training and stopping

Fresh teacher initialization:25 epochs, all FIT cells for normalization/key inference, farthest192 for teacher updates. The two activity ranks at the same K reuse the identical zero-predictor-update upstream checkpoint.

Fresh predictor: full FIT passes,14 minibatches per pass. Backbone/activity rates are .001 through pass8, .0003 through16 and .0001 thereafter, with the existing group multipliers. Basis learning starts after four warmup passes at .0001. Signed gain updates occur once per complete pass. All arms use the same full-gene MSE/VarPro formulation and one reference-derived scalar MSE weight.

This is alternating training. Within a pass, gradients update D and recompute donor values. After each changed-basis pass, rebuild all dependent features and the control predictor, then adapt the teacher for one epoch and regenerate keys. SVD/ridge fits and the control model are not part of a single autograd graph. Every scored checkpoint contains dependencies refreshed for its exact current basis.

The reference runs32 predictor passes. Competitive candidates run at least16 and at most32. Every four passes compare candidate and reference at the same pass on82 TUNE identities. Prune only after two consecutive checks with mean TUNE delta below−0.010 and upper paired95% bootstrap bound below−0.005; earliest pruning is pass8. These are compute gates, not formal multiplicity-adjusted significance tests. After pass16, two successive four-pass windows without0.0005 improvement in best TUNE trigger plateau stopping.

Retain each arm's best TUNE checkpoint. Seal predictions before separately scoring HOLD. HOLD remains development evidence. Report trained and selected epochs so adaptive-budget endpoints are not presented as a uniform-budget benchmark. This screen does not establish seed robustness.

## Execution checks

K32 and K256 input integration passed: exact cached/fresh graph parity, query-response exclusion, valid fresh teacher and predictor construction. The training integration also checks nonzero basis/activity gradients, changed Family64 after a basis update, orthogonality retraction and preservation of64 decoder hidden units. Checkpoints retain the full dependency state and optimizer state. Individual execution stages have90-second timeouts, and jobs have explicit wall-time limits.

Machine-readable protocol: `archive/configs/full_basis_dependency_sweep_20261001.json`.

## Reference clarification before HOLD access

The original implementation used fixed B210 with a free rank64 activity map as the pruning reference. To match the requested `K_full=210, K_shared=64` composition exactly, an additional fixed210/shared64 reference is run for 32 passes using the identical rebuilt upstream initialization, objective, seed, batch stream, and teacher adaptation schedule. It learns `V=Q C=B A`, where `B=Q R` and `A=R^-1 C`. Only the activity map is restricted; the old retrieval basis and its compatible residual encoder remain fixed.

This reference has a separate method receipt and output namespace. It does not overwrite or invalidate any original checkpoint. The final scorer verifies all ten seals before reading HOLD outcomes, reports comparisons against both references, and checks that original stopping points also satisfy the same deficit criterion against the composed reference or the reference-independent plateau rule. Original pruning decisions remain labeled as using the free-map reference.
