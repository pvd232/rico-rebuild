# Broad FIT distillation with fresh residual initialization

Follow-up under the user's explicit authorization to push for fresh initialization preserving approximately0.58HOLD. The aligned96epoch panel fit the reference well on FIT but remained around0.5784HOLD. This panel tests two remaining hypotheses: wider function supervision is needed between FIT examples, and randomizing the GNN's residual branches destroys a useful initialization property.

## Fresh initialization and training scope

All inference models start without trained parameter values. The random arms retain the preceding fully randomized student/GNN initialization. Canonical arms call the original GraphStudent constructor: a fresh random176D student is extended with a zero64D graph-input block; GNN message starts at identity, GenePT projection at zero, mixing at0.38. These are standard architecture initialization values, not copied trained weights. The primary canonical seed is the same initial seed used by the historical model; an alternate-seed arm resets the student with a different seed while retaining the zero graph block. This distinction must remain explicit in interpretation.

Every retrieval matrix is a newly sampled orthogonal192x192 matrix, initially neutral between response-query and Family64 coordinates. No legacy5/4metric weighting is encoded. Matrix and positive temperature are learned. The teacher, its keys, raw FIT donor coefficients, descriptors, original graph topology/seeds and readout remain frozen. The distillation arms obtain query and neighborhood targets from the old predictor on real or synthetic FIT inputs; the canonical_original control retains the original cell-teacher and observed-response supervision alongside KL. This is fresh model distillation, not independent discovery of the scorer or joint teacher–student training.

## Seven arms

| Arm | Student/GNN initialization | FIT noise SD | Synthetic examples per real query |
|---|---|---:|---:|
| canonical_original | Original fresh constructor; original response/identity objective | 0 | 0 |
| random_broad05 | Fully randomized, as before | 0.5 | 4 |
| random_broad1 | Fully randomized, as before | 1.0 | 4 |
| canonical_local | Original fresh constructor | 0.1 | 1 |
| canonical_broad05 | Original fresh constructor | 0.5 | 4 |
| canonical_broad1 | Original fresh constructor | 1.0 | 4 |
| canonical_alt_broad05 | Alternate fresh student seed; standard residual branches | 0.5 | 4 |

Noise is scaled by FIT coordinate standard deviations for descriptors and unknown graph-node seed/text values. Observed nodes, graph topology and weights are preserved. Synthetic queries retain the corresponding FIT root's self-donor mask. Query/donor keys/values remain aligned, and donor features are never perturbed. No synthetic query is assigned an observed response. No HOLD/TUNE features or oracle outputs enter optimizer steps.

The canonical_original control uses the original cell-teacher identity target, observed response loss and KL1, without augmentation. This isolates canonical versus randomized residual initialization against the previous orthogonal_original_long arm. Other arms use loss=0.5*(real aligned query-cosine loss+synthetic aligned query-cosine loss)+0.5*(real donor KL+synthetic donor KL). Their targets are the frozen original student's query and self-excluded donor distribution on the same inputs, with no observed-response term. All arms omit matrix penalty and warmup. Repeats change the number of synthetic examples averaged, not their combined loss weight.

All arms train96epochs with the previous schedule: both LRs1e-3 through32,3e-4 through64,1e-4 through96; AdamW encoder decay1e-4, scorer decay0; batch128 real queries; clip5. Save0/8/16/32/64/96 plus original baseline:43checkpoints. Preserve optimizer and RNG states. Orthogonal seed124367; fully random encoder seed124267; alternate canonical student seed125367; minibatch seed123489; augmentation seed124080. The default canonical constructor uses its pinned historical initialization seed.

## Gates and comparison

Reuse the unchanged aligned module's oracle, KL, augmentation and batched-query helpers; verify its source against archived run36362793444. Verify baseline parity, all fresh initializations, neutral metric geometry, no copied trained student matrices, and canonical zero/identity blocks. Initial graph gradients are expected to be zero in canonical arms because the graph input block is zero; require finite nonzero message, GenePT and mixing gradients on the second minibatch, after that block learns its first update. Replay every checkpoint and regenerate every initialization and FIT oracle target in a new process. Publish and verify all cloud files.

This is an adaptive development follow-up, one seed per declared initialization. Compare canonical_local against the earlier random orthogonal_augmented arm to isolate initialization at the same augmentation and schedule. Broad arms also increase synthetic sample count. HOLD is the user-directed selection criterion; TUNE diagnostic. No ensembles and no alternate scoring population. The authoritative freeze is unchanged during exploration.
