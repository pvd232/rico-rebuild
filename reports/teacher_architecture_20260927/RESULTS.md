# F+C teacher architecture results — 2026-09-27

> **Current go-forward decision (2026-09-27):** The 0.58 target was reached: **equal original/FiLM spectral-G prediction blend, response gain 1.1, shift 1,000,000 (HOLD 0.5800509552)**. TUNE is diagnostic only. See [the authoritative decision](../DIRECT_MIL_GO_FORWARD.md). The panel selection below is historical.

None of the three changes produced a material mean HOLD gain across the three paired seeds. Mean blending is effectively unchanged, FiLM has mixed seed effects, and the separate key projection lowers TUNE and HOLD in every seed.

The preregistered rule selects mean blending: mean TUNE improves by 0.0000148913 and it wins2/3 seeds. Its mean HOLD change is -0.0000120658. The selected model is pinned separately in ../../configs/frozen_direct_mil_teacher_architecture_candidate_2026-09-27.json. This formal panel selection is not evidence of a meaningful performance improvement; the earlier simpler F+C reference is unchanged.

## Paired three-seed means

| Teacher | Mean TUNE | TUNE SD | Mean HOLD | HOLD SD | Mean HOLD change | TUNE seed wins |
|---|---:|---:|---:|---:|---:|---:|
| F+C baseline | 0.34923297 | 0.00048982 | 0.57452812 | 0.00263125 | +0.00000000 | — |
| Mean/attention blend | 0.34924786 | 0.00045893 | 0.57451605 | 0.00262257 | -0.00001207 | 2/3 |
| FiLM conditioning | 0.34891207 | 0.00112439 | 0.57446566 | 0.00320343 | -0.00006246 | 1/3 |
| Separate key projection | 0.34796824 | 0.00110486 | 0.57186158 | 0.00331312 | -0.00266654 | 0/3 |

Sample SD is across teacher/student seeds. All upstream inputs and the evaluation population are fixed.

## Every seed

| Seed | Teacher | TUNE | HOLD | HOLD change vs paired baseline | Selected teacher epoch | Teacher FIT LOO |
|---:|---|---:|---:|---:|---:|---:|
| 123460 | F+C baseline | 0.34968701 | 0.57756506 | +0.00000000 | 15 | 0.73993701 |
| 123460 | Mean/attention blend | 0.34967737 | 0.57754429 | -0.00002077 | 15 | 0.74000525 |
| 123460 | FiLM conditioning | 0.35020866 | 0.57798735 | +0.00042229 | 15 | 0.74287868 |
| 123460 | Separate key projection | 0.34910069 | 0.57528594 | -0.00227912 | 35 | 0.75320613 |
| 123461 | F+C baseline | 0.34929804 | 0.57293057 | +0.00000000 | 15 | 0.74125952 |
| 123461 | Mean/attention blend | 0.34930193 | 0.57298637 | +0.00005581 | 15 | 0.74156559 |
| 123461 | FiLM conditioning | 0.34832202 | 0.57172489 | -0.00120568 | 35 | 0.74381226 |
| 123461 | Separate key projection | 0.34689322 | 0.56867220 | -0.00425837 | 40 | 0.75546139 |
| 123462 | F+C baseline | 0.34871387 | 0.57308874 | +0.00000000 | 10 | 0.73904735 |
| 123462 | Mean/attention blend | 0.34876430 | 0.57301750 | -0.00007123 | 10 | 0.73897791 |
| 123462 | FiLM conditioning | 0.34820552 | 0.57368475 | +0.00059601 | 25 | 0.74192482 |
| 123462 | Separate key projection | 0.34791080 | 0.57162660 | -0.00146214 | 35 | 0.75262290 |

## Descriptive paired HOLD intervals

| Variant minus baseline | Mean change | Crossed seed/perturbation bootstrap 95% interval |
|---|---:|---|
| Mean/attention blend | -0.00001207 | [-0.00010482, +0.00007952] |
| FiLM conditioning | -0.00006246 | [-0.00240093, +0.00190456] |
| Separate key projection | -0.00266654 | [-0.00591264, +0.00035745] |

All intervals include zero. These2000-resample intervals use only three seeds and omit model-selection uncertainty; HOLD was already observed during earlier development.

## What the diagnostics show

**Mean blending:** the original final pooling is already close to uniform. Its mean effective cell fraction is96.49%; the blended model reaches96.72%. The learned mean shares are10.73%,10.84%,10.61%, starting from10%. The effect on predictions and seed variability is correspondingly small. This refers to final weights over contextualized cell embeddings; it does not measure how strongly earlier self-attention uses each original response cell.

**FiLM:** the new branch is active, with mean absolute gamma approximately0.219,0.289,0.262 across seeds. It improves teacher FIT LOO but yields HOLD changes +0.000422,-0.001206,+0.000596. The canonical seed alone would look favorable; the paired three-seed mean does not improve.

**Key projection:** mean teacher FIT LOO rises from0.740081 to0.753763, while mean student HOLD falls by0.002667 and all three TUNE scores decline. The learned matrices are nearly singular: minimum singular values range9.42e-5–4.04e-4 and condition numbers range5101–20822. Their key geometry is also less consistent across seeds. These observations are consistent with extra teacher flexibility fitting FIT retrieval without improving student generalization; they do not isolate matrix conditioning from the later teacher checkpoints selected by the unchanged FIT criterion.

| Teacher | Parameters | Mean effective final-pooling fraction | Mean cross-seed key-geometry correlation |
|---|---:|---:|---:|
| F+C baseline | 286,162 | 0.964945 | 0.914372 |
| Mean/attention blend | 286,163 | 0.967242 | 0.914765 |
| FiLM conditioning | 302,674 | 0.959520 | 0.910134 |
| Separate key projection | 302,546 | 0.953795 | 0.868270 |

Effective cell count is1/sum(pool_weight^2), divided by valid bag size for the fraction. Cross-seed geometry correlates pairwise key cosines on128 fixed FIT perturbations and is invariant to global rotations of a latent space. These are descriptive diagnostics, not selection metrics.

## Implementation and controls

- Mean blend: one global learned convex gate, starting10% masked mean and90% learned attention. The mean is taken after the existing cell self-attention/residual normalization.
- FiLM: gamma is a128→128 affine function of F+C; beta is the existing identity MLP. Zero gamma initialization exactly recovers the additive baseline.
- Key projection: a bias-free128×128 linear map initialized to identity; only normalized retrieval keys use it. The coefficient decoder still receives the original pool.
- Common initial tensors and batch order are matched within each seed. Nine new teacher/student fits ran; three cached baseline pairs were replayed.
- The inherited teacher loop is unchanged except its diagnostic callback. Teacher budget40 epochs with FIT LOO selection; student16 epochs. Response64, four heads, student176/K1, losses/scorer, cluster predictor and shift1000 remain fixed.
- No variants were combined. These results apply to the specified initializations and training budget.

## Verification and provenance

- Executed source commit: `914a1e5f336e281dc9180051efcdcabc4a97b719`.
- Actions: https://github.com/pvd232/rico-rebuild/actions/runs/36295392891 (success; L4 job3m58s).
- Initialization/zero-gate forward error:0. Cell-permutation maximum error:1.7881393e-7. Masked-padding maximum error:0. All new parameters received nonzero finite probe gradients.
- Changing the key projection altered keys and left coefficient predictions exactly unchanged in the preflight.
- Independent-process replay regenerated all12 teacher/student pairs and all saved prediction fields with maximum error 0. All three baseline scores reproduced exactly.
- Scoring truth SHA256: `cab3e8d540bd9f7f17d32047de896fa4ebe00387efae98277b468995f41cad66` (same original current-treated/current-controls population).
- ViperCloud revision: `c4a6f5da85ba05d5a3325243d7de0a4eb0f347b810d7e03715167a0c58bdfeb3`.
- Cloud prefix: `experiments/direct_mil_teacher_architecture/36295392891-1/`.
- All 184 cloud files verified by hash (357,296,480 bytes).
- Selected student SHA256: `0c48ba52a4cf5e84696952c8605e8ae887c3096805cc9c3e4057304fe826bc8f`.
- Selected teacher SHA256: `7cf91fc33d9d59b7db695a6964e049055e0746c00d93154f2b320847a1b48b06`.
- Selected teacher-key SHA256: `78d38045c0c7a8f69f3d13634eae2c6cf06f0cb75f4107898aac7f8d0f873788`.

Exact scores and intervals: results.json. Decision: tune_freeze.json. All checkpoints: model_manifest.json. Architecture diagnostics are inside each models/seed/arm folder, with independent replays. Preflight: preflight.json. Cloud verification: cloud_results.ref.json.
