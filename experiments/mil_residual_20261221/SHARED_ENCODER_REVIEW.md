# Shared annotation encoder for MIL

**Design review at [6c0abfe0](https://github.com/pvd232/rico-rebuild/tree/6c0abfe01da9b0dfc558e5579c90cc8e453de7ed/experiments/mil_residual_20261221)**

Two independent reviews covered gradient flow and statistical evidence. Both recommend a controlled comparison. At review time, no shared process head had been trained. The measured models use the direct experiment drivers in this directory. The production library has evolved separately.

## What would change

Use [learn256](WIDE.md) as the starting point. Its annotation projection already serves both queries and FIT donors. Keep the shared 6,766 × 256 weight matrix, SVD initialization on 1,703 FIT rows, 403 inactive weight rows fixed at zero and FIT-only feature scaling. Let Z denote the projected, FIT-standardized features before student noise. The 112 interaction features still join the student after this projection. The teacher keeps its starting annotation covariates. Neither interaction features nor privileged teacher features enter the new head.

| Path | Proposed operation | What learns |
|---|---|---|
| Regulatory graph | Use initial SVD cosine scores for missing-node imputation throughout training. Reapply the current donor mask and query exclusion before taking 16 eligible donors. | Existing graph network and student remain trainable. The initial cosine table is constant. |
| Masked FIT objective | Recompute cosine similarities between current Z for minibatch rows and all FIT rows. Exclude hidden donors and self. Use the nearest 16 with temperature 0.18 to reconstruct the detached observed 64-vector. | Gradients through the selected scores update the shared projection. Discrete membership has no gradient. |
| Process objective | Predict a fixed 2,981-dimensional direct activity vector from clean Z using one bias-free linear layer. | The head and shared projection receive gradients. Drop the head during inference. |
| Final retrieval and expression | Keep the learned metric over eligible FIT donors, teacher alignment, rank-32 process decoder, reconstruction head, residual scale 0.75 and donor reliability. | Existing training rules. The 16-donor restriction applies to graph imputation and its auxiliary objective only. |

The proposed supervision is a shared representation across tasks. The regulatory network and process decoder retain their individual weights. The model still learns from FIT responses. There is no Response64 or Control64 initialization of the annotation map.

## Implementation contract

1. **Construct the targets once.** In a separate, newly initialized [ProcessProgramEncoder](../../src/rico/domain/mil/programs.py), evaluate depth-zero `activities()` under `no_grad` with initial role effects. This is a signed, pooled, normalized vector. Use the implementation of [process_probe.py](process_probe.py), with the same gene ordering and a recorded hash of the target table, role initialization, coverage and row IDs. These are prior-derived targets. Do not use fitted coefficients, expression loadings, live role weights or the response-initialized program matrix U. Verify 1,404 covered FIT rows and exclude the 299 uncovered ones. Annotations and processes may share source facts, so the target need not supply independent biological evidence.
2. **Separate live from fixed similarities.** [raw_fit.py](raw_fit.py) installs initial proxies. Keep the fixed main path. Compute the masked objective from clean Z in training without assigning its similarities to `model.core.step_similarity`. The current [wide.py](wide.py) reads that same attribute for its loss and [step_patch.py](step_patch.py) reads it for graph inference. Detaching a live table still changes neighborhoods. Disabling dynamic proxies alone removes the table the old loss expects. A row-by-FIT implementation should reproduce the original [proxy loss](wide.py) given identical starting inputs, double standardization where applicable, tie ordering and masks. Use explicit row maps between the graph and perturbation axes.
3. **Train on covered FIT rows.** Add a bias-free 256 × 2,981 head (763,136 trainable weights). Use a dedicated seeded generator, identical initial weights for the real and shuffled arms, the same optimizer schedule as the projection and no extra weight decay. Compute the mean of one minus cosine similarity on covered minibatch rows. Skip this term when the batch has no covered rows. Uncovered rows still receive ordinary MIL supervision and may affect FIT normalization statistics. Keep a zero gradient on the 403 unsupported annotation loadings. Validation and test outcomes never enter either auxiliary target.
4. **Preserve the comparison.** Start with the existing MIL objective including the learned reconstruction head, add 0.1 times normalized masked donor error and, in the two process arms, 0.01 times process cosine loss. The latter is a proposed initial scale, not an empirical optimum. Log each weighted loss and its gradient norm on the shared projection separately, plus pairwise gradient cosines. Check that every active term reaches the shared weights and no gradient reaches the target snapshot. Keep head initialization from changing the teacher, minibatches, hiding or student noise streams.
5. **Keep the process correction separate.** Primary evaluation uses no process adjustment. For a secondary inference sensitivity check, reweight the selected graph donors by adding process cosine after temperature scaling. Include a matched shuffled correction. The current [process_replay.py](process_replay.py) hook only runs on the dynamic path, which fixed cached proxies bypass. Explicitly route the frozen scores through the same eligible selection and reweighting code. Require zero-correction parity, unchanged donor IDs and a measured change in the actual imputed vectors when corrections differ among eligible donors. Keep the existing learned final retrieval unchanged.

## Minimal comparison

| Arm | Main proxy | Masked loss | Process target | Question |
|---|---|---|---|---|
| A, learn256 | Fixed | Off | None | Prior reference if replay parity holds |
| B | Fixed | On | None | Does masking help without changing main neighbors during training? |
| C | Fixed | On | Real | Does shared process supervision improve on B? |
| D | Fixed | On | Shuffled | Is the correspondence between gene and process important? |

Use three seeds 123464–123466 and a fixed student epoch 16 on the 32-pass schedule. That is nine new fits if A passes replay parity, otherwise repeat A. Check identical input digests, model initialization outside the new head, stochastic streams, FIT masks, code versions, evaluation IDs and score definitions. For D, permute complete rows within covered FIT strata matched by number of nonzero process groups. Preserve uncovered rows. Use a fixed recorded permutation independent of optimization seeds, log unchanged rows and any pooled small strata. The single permutation controls one alternative explanation. Repeat permutations if advancing a claim of process specificity.

Report C minus B and C minus D as the main comparisons, B minus A as the architecture isolation check. Use the same perturbation-level Pearson delta, individual seed scores and paired perturbation intervals as before. Require positive evidence against both controls for a biological interpretation. Beating a harmful shuffled target alone is insufficient. A positive effect only with inference correction belongs to reweighting. Treat results on these reused splits as exploratory. A claim that the response-supervised reference has been replaced also requires a direct matched comparison to that reference.

## Evidence and limitations

These are mean differences in HOLD Pearson delta. The review paired the saved arrays by perturbation and seed, averaged differences across seeds and resampled 272 perturbations 20,000 times with seed 1221. The intervals describe perturbation variability conditional on these seeds. They are unadjusted for multiple comparisons.

| Measured contrast | Change | Paired 95% interval |
|---|---:|---:|
| Masked vs unmasked, both learned graph | +0.000504 | [+0.000082, +0.000970] |
| Same two checkpoints with initial proxies restored at inference | +0.000380 | [−0.000026, +0.000821] |
| Masked learned graph vs fixed learn256 | +0.000510 | [−0.000443, +0.001433] |
| Bounded process correction on masked checkpoint | +0.000131 | [−0.000139, +0.000448] |

The first two contrasts come from [wide.zip](archives/wide.zip), keys mask256 and graph256, then initial in each arm. About 75% of the mean difference remains when restoring the initial proxies. Both networks still trained with live proxies. The ratio cannot identify which weights benefited. The third row explains why learn256 is the relevant comparison. The fourth comes from [process_probe.zip](archives/process_probe.zip), bounded versus mask256. It improved 137/272 HOLD queries, with a near-zero median change. The [simple donor test](PROCESS_PROBE.md) shuffled only the unbounded donor rule. A bounded full-model placebo remains outstanding.

The [earlier TxPert operator comparison](../../docs/results/direct_mil_gap/IDENTITY_MIGRATION_RESULTS.md) changed graph inputs and used a different evaluation population. It cautions against wholesale replacement. The [process depth study](../../docs/results/direct_mil_gap/regulatory_priors/process_depth_trace_v1/RESULTS.md) found limited additional signal from deeper propagation in that earlier architecture. [TxPert](https://www.valencelabs.com/wp-content/uploads/2025/05/TxPert.pdf) supplies precedent for preserving graph provenance and [GraphMAE](https://arxiv.org/abs/2205.10803) for masked feature reconstruction. Neither evaluates this auxiliary process objective.

## Review checks already performed

A small CPU autograd check used PyTorch 2.14, seed 1221, 1,703 synthetic FIT rows, 128 queries, 341 hidden donors, 32 synthetic input features, a 256-wide projection and a 2,981-wide head. The existing proxy loss on detached scores had no gradient. The live loss had a nonzero weight gradient. The process loss reached both the head and projection and left detached targets and excluded predictions without direct gradients. After perturbing the projection, recomputed detached scores changed 77 of 128 eligible donor sets while the stored table preserved every set for the same mask. An additional hidden donor was excluded when the mask changed. These are mechanism checks. See the [subsequent experiment](SHARED.md) for training, integrated replay parity and process-head performance.
