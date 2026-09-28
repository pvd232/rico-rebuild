# Fresh inference training with aligned targets, September27,2026

The user explicitly authorized pushing harder for a fresh initialization that preserves approximately0.58HOLD. The first eight-arm panel showed a fresh KL1 model still improving slowly at24epochs, stronger KL failing to close the gap, and unanchored training lowering FIT loss while HOLD worsened. This panel tests longer training, neutral random metric geometry, aligned supervision and staged FIT-only distillation. These are development experiments on the original scoring population; no ensembles or other stream's scores.

## Hypotheses

The original fresh objective combines alignment to response-cell teacher keys with KL targets produced by the old student's queries. Those query targets differ. Test replacing the direct identity target with the actual frozen student's query, so identity and neighborhood supervision agree. This is a hypothesis about optimization/generalization, not an established explanation of the earlier gap.

A square iid Gaussian projection introduces anisotropic distortions before training. A random orthogonal projection has W^T W=I and preserves the input geometry. It is freshly sampled and encodes no old5:4weighting. With unit query/key and Family vectors, its initial logit is4.5cos(query,key)+4.5cos(Family,Family); generally it is9cos(concatenated inputs), including zero-Family edge cases. The full matrix and temperature then learn freely. The original Gaussian arm remains as a control.

Finite FIT examples may not determine the old predictor's function well between observations. For selected arms, add0.1FIT coordinate-standard-deviation noise to FIT descriptors and unknown graph-node seed/text values. Leave observed graph nodes, topology and graph weights unchanged. The frozen model supplies aligned query and donor-distribution targets for these synthetic inputs. No observed response is assigned to synthetic examples; any task-response loss uses real FIT queries only. No HOLD/TUNE feature, target, prediction or oracle evaluation enters optimizer steps.

## Seven arms

| Arm | Metric initialization | Identity target | Real response weight | FIT augmentation | Query-only warmup |
|---|---|---|---:|---:|---:|
| gaussian_original_long | Gaussian | Cell teacher key | 1 | 0 | 0 |
| orthogonal_original_long | Random orthogonal | Cell teacher key | 1 | 0 | 0 |
| orthogonal_aligned | Random orthogonal | Frozen student query | 1 | 0 | 0 |
| orthogonal_distill | Random orthogonal | Frozen student query | 0 | 0 | 0 |
| orthogonal_augmented | Random orthogonal | Frozen student query | 0 | 0.1SD | 0 |
| orthogonal_staged | Random orthogonal | Frozen student query | 0 | 0.1SD | 16epochs |
| orthogonal_staged_response | Random orthogonal | Frozen student query | 0.25 | 0.1SD | 16epochs |

All student/GNN weights start identically to the previous fresh panel, with no trained inference weights loaded. Gaussian matrix initialization also matches that panel. Orthogonal matrix uses seeded QR and a neutral learned temperature initially1/9. Teacher, FIT keys/values, upstream descriptors, graph construction/seeds, decoder, control shift and gain stay frozen. This is fresh inference training/distillation, not a newly trained response teacher or independent rediscovery of the old scorer.

## Objective and schedule

Identity=1−cos(query,target). Response=raw coefficient MSE+0.2*(1−coefficient correlation). KL=KL(frozen FIT oracle donor weights||current weights), self-excluded, detached targets, float64 log-softmax. For nonaugmented arms: identity+KL+response_weight*response. For augmented arms: average real/synthetic identity plus average real/synthetic KL, plus response_weight*real response. In staged arms, the first16epochs use only averaged query identity; matrix/temperature receive no gradients, then joint optimization begins. There is no matrix penalty.

Train96epochs, evaluating0/8/16/32/64/96:43checkpoints including the original frozen baseline. AdamW, batch128, clip5, encoder WD1e-4, scorer WD0. Both LRs are1e-3 for1–32,3e-4 for33–64,1e-4 for65–96. This changes the previous conservative post16epoch schedule, so the longer-training control tests the combined schedule rather than epoch count alone. Seed123460, encoder reset seed124267, orthogonal seed124367, minibatch seed123489, augmentation seed124080. Save optimizer and RNG states at each evaluated trained checkpoint so continuations are exact and resumable.

## Verification and completion

Require original baseline parity, previous initialization/source gates, equal encoder initialization across all arms, W^T W≈I and neutral-logit checks for orthogonal initialization, equivalence of batched-query and original inference paths, identical KL values to the earlier implementation, detached oracle targets, nonzero query/donor projection and GNN gradients, no self-donation, and unchanged observed graph nodes under augmentation. Regenerate oracle targets and both initializations in a fresh process; replay every checkpoint, shift/readout and prediction; hash optimizer checkpoints. Publish and verify source/code and all artifacts in ViperCloud.

HOLD remains user-directed development selection and TUNE diagnostic. One seed initially; candidate refinement/confirmation may follow under the user's explicit authorization. Do not label tiny score changes as meaningful gains. Frozen go-forward and policy pointers remain unchanged until a concrete final candidate is assessed.
