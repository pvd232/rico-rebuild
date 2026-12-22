# Can the heterogeneous graph improve an already trained encoder?

**RICO · post-fit experiment · 21 December 2026 · protocol 1**

The primary test starts with the 180-update annotation encoder and freezes it. One copy keeps its original graph parameters. The other trains the message operators in both heterogeneous graph layers for 180 further updates. Both copies make predictions through the same frozen query readout, retrieval mechanism and decoder.

The target is better prediction of measured responses. A better donor ranking alone cannot establish that. The archived experiment already exposed TUNE and HOLD, so both serve as exploratory panels. The experiment is separate from the U/A/B/C/D study of where to apply supervision during full training.

## What the model learns

Dynamic imputation supplies a missing response vector to the graph. For a query with a hidden response, the annotation projection identifies similar eligible FIT perturbations. The archived routine combines 16 donors at temperature 0.18. Their weighted responses give the graph an initial estimate. Changing the projection can change those donors even with every graph parameter frozen.

The graph then combines information from several types of neighbors. **G** denotes only source, target, value and attention parameters of active relation operators in the two layers. They can learn how much information to pass between existing neighbors. The static neighbor lists, self transforms, relation gates, response injection, teacher, final query network, retrieval weights and decoder stay fixed. Gradients can pass through a frozen calculation to reach an earlier trainable parameter. Hard neighbor indices have no gradient.

**W** is the 6,766 × 256 annotation projection. W0 is the epoch-16 value. W180 is the saved value after the earlier full-bank neighborhood training. The 403 columns with no FIT variation stay inactive. The inputs retain SVD256, all annotation columns and direct STRING112 throughout. The static switch enables or disables only STRING messages. Both conditions retain dynamic imputation. No physical, spectral or diffusion block is added.

## Registered comparisons

Cross each row with seeds 123464, 123465 and 123466 and both static settings. The 48 work orders include 12 replays and 36 continuations. Every continuation begins with fresh optimizer state. No checkpoint selection occurs.

| Arm | Starting W | Trainable | Neighborhood loss |
|---|---|---|---|
| R | W0 | None | Replay epoch 16 |
| W180 | W180 | None | Replay saved encoder |
| G180 | W180 | G | Query |
| G | W0 | G | Query |
| M | W0 | W | Annotation |
| Q | W0 | W | Query |
| J | W0 | W and G | Query |
| D | W0 | W and G | Half annotation and half query |

**Primary effect** is G180 minus W180 with static STRING enabled. This asks whether another 180 updates confined to G improve the frozen W180 system. G180 has 360 cumulative updates after epoch 16. This comparison cannot establish superiority to an equally long continuation of W.

**Matched test** is J minus Q. Both use the same starting point, anchors, objective and update count. A positive effect measures the incremental benefit of letting G move when W can also move. G minus R checks graph training at W0. J minus G checks whether W contributes during graph training. Q minus M isolates loss placement. D minus J tests the dual loss. D minus M compares dual training with projection supervision. M differs from the archived full-bank W180 protocol.

The dependence on initialization is (G180 − W180) − (G − R). The static interaction is the primary gain with messages on minus the same gain with messages off. The switch also changes the underlying epoch-16 fit. Interpret this as an interaction between fitted systems. It cannot identify a particular edge or isolate dynamic imputation itself.

## Training contract

1. Construct the teacher once from 1,703 FIT response vectors of length 5,000. Exclude self, keep the 96 highest cosine similarities, and normalize with softmax at temperature 0.20. Resolve top-96 boundary ties by canonical FIT order. Detach the complete teacher.
2. Cycle through one SHA-256 permutation per seed. Every update selects 128 distinct anchors. Hide them and 213 additional FIT responses from the graph, using the same hidden set for all candidate roots. Also exclude each root's own response. Every perturbation is an anchor 13 or 14 times.
3. Compute the full FIT bank at the requested layer, either the 256-dimensional annotation embedding or the 128-dimensional graph-conditioned query. Standardize columns over FIT, normalize rows and compare each anchor to all 1,702 other rows. Use temperature 0.10. Minimize mean cross-entropy against the teacher distribution with gradients through both sides of the student similarity.
4. Run 180 AdamW steps with learning rate 0.0008, betas 0.9 and 0.999, epsilon 1e−8, global gradient clip 5, weight decay 0.0001 on W and zero on G. Use evaluation mode to remove dropout. No response loss or process loss enters this continuation.

The worker keeps the FIT bank and masks on the device. It checks reference predictions before fitting, independently replaces hidden packed and proxy values, probes one visible root's own response, checks a visible positive control and repeats the forward and gradient calculation. It rejects unexpected changed tensors, missing block gradients, invalid movement and inactive annotation drift. These are executable checks on sampled inputs. A full proof that every archived graph kernel implements the exclusion predicate remains outside that coverage.

## Scoring and decision

Freeze all 48 receipts before opening either target file. Align unique perturbation IDs. For each query, compute Pearson over the 5,000 response coordinates. Each coefficient is truncated toward zero in units of 10⁻¹² using integer centered sums. Reject nonfinite, lossy or constant rows. The quantization error per simple paired change is below 2 × 10⁻¹². Keep the original output coordinate order fixed.

Use the same genes and seeds in each contrast. Average the three seeds within each perturbation, then weight perturbations equally. Report seed effects, strict win fraction and the 500th and 19,500th ordered means from 20,000 paired perturbation resamples with PCG64 seed 1221. The interval conditions on the fixed seeds. Report HOLD overall, its selected eight and the remaining 264 separately. The eight are ZCRB1, MTPAP, GFER, ELP5, SRBD1, RNMT, SAP18 and CDC123. Flag any negative eight-gene mean change or nonpositive gain on the other 264. A positive point estimate supplies no proof of noninferiority.

**No promotion from archived scores.** The proposed internal validation takes 272 of the 1,703 original FIT IDs by a fixed salted hash before new fitting. Rebuild the upstream model, matching, projections, scalers, teacher and donor bank exclusively on the other 1,431. Adjust hidden count to 287 and recompute unsupported columns. The archived worker is deliberately locked to 1,703 and cannot certify that refit. Require a positive lower interval endpoint and at least two positive seed effects on the registered primary contrast. Treat every other contrast as exploratory. An internal resplit still shares the historical dataset.

## Evidence required for a result

| Boundary | Required evidence |
|---|---|
| Source and data | Committed VIPER workspace, environment lock, reviewed FIT-only package digest, six epoch-16 hashes, six W180 hashes, reference predictions, manifest, priors and isolated target hashes |
| Training | VIPER stage output for each seed and setting, replay parity, mask tests, parameter allowlist, step traces, changed state and predictions |
| Seal | Separate VIPER stage consuming six producer artifacts, every required receipt and file digest checked |
| Numerical replay | Independent Lean executable recomputes centered integer products from paired binary32 rows and checks the claimed signed bin |
| Reporting | VIPER requires certified evaluation for each endpoint. The metric is tied to a pinned Lean rational definition. Reload each original result, replay publication verification and verify the exported bundle against its manifest digest |

The Lean theorems establish exclusion properties of the specified donor rule, uniqueness of the unsigned magnitude bin, identity for a constant mean, zero self-contrast and undefined empty paired panels. VIPER checks the rational metric implementation against its specification. The signed row checker is an executable Lean replay. The selection of IDs, construction of contrasts, bootstrap draws and ranks, and the mapping from tensors to records remain trusted program steps. A second implementation recomputes every endpoint with bootstrap multiplicities and compares exact fractions after the stage. The formal claims do not extend to PyTorch, CUDA, statistical generalization or biological causation. Training losses and gradient traces are diagnostics only.

**Release rule.** Withhold a scientific claim if any required check fails, if an input or producer is unresolved, or if the claim exceeds the verified scope. A completed proof fixture supplies no evidence that a fitted model improved.
