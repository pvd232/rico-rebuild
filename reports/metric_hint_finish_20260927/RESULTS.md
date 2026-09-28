# Fresh unified scorer preserves 0.58 in both tested initializations

**Requirement correction:** The user rejected this result as satisfying fresh response-supervised learning. These scores demonstrate imitation of the previous predictor. This is a historical distillation result, not the go-forward candidate for the corrected objective. See [the fresh response-training protocol](../direct_mil_fresh_response_protocol_2026-09-27.md).

Both freshly initialized student/GNN/shared-metric trajectories exceed HOLD 0.58 at the fixed total epoch 160 endpoint. Initialization 1 is pinned as the candidate. Each checkpoint is one model; there is no ensemble or checkpoint averaging.

| Model | HOLD PearsonDelta | TUNE PearsonDelta |
|---|---:|---:|
| Original frozen model | 0.580234147869 | 0.348764105755 |
| Fresh initialization 1, epoch 160 | 0.580274956326 | 0.348507139223 |
| Fresh initialization 2, epoch 160 | 0.580069086898 | 0.348862985167 |

The differences from the original are +0.0000408085 and -0.0001650610. This is evidence for preserving the development score in these two initializations, not a meaningful accuracy improvement. HOLD was used adaptively throughout development; the two initializations share the same population, batches, augmentation and oracle. They are not independent evaluation datasets.

Use [fresh_candidate.json](fresh_candidate.json) as the complete handoff receipt. The original authoritative freeze and `configs/direct_mil_go_forward.json` are unchanged.

## What is fresh, and what is inherited

The inference student MLP, learned GNN transformations, shared 192x192 metric and temperature started from fresh initialization. All student/GNN Linear modules were reset, including graph input, message and GenePT projections. LayerNorm used its standard initialization. The metric began as a random orthogonal matrix with neutral geometry, without the old 5/4 block weighting. Its temperature began at 1/9 and was learned. The two encoder/orthogonal seeds are 124267/124367 and 125267/125367.

The response-cell teacher and its FIT keys, upstream descriptors, graph construction and seeds, donor responses, decoder and control readout stayed fixed. The old epoch 17 predictor supplied detached training targets. No trained inference parameter values were copied into the fresh learner.

This is distillation into a fresh inference network. It does not establish independent discovery of the old predictor's behavior or fresh training of the entire response-teacher/student pipeline.

## What the successful training does

The old predictor supplies three kinds of supervision on FIT inputs:

1. The normalized 128D query.
2. The self-excluded distribution over donor perturbations.
3. Five internal representations: graph output 64, first Linear 256, first LayerNorm 256, second Linear 256 and the query 128 before normalization.

Matching donor probabilities constrains the inference behavior. Matching internal representations gives the fresh graph and MLP layers local targets while they learn that behavior. The latter is the key extra supervision in this recipe. Each layer's MSE is divided by the frozen predictor's FIT mean squared activation, floored at 1e-4; the five normalized losses are averaged.

Each real FIT query also produces four synthetic inputs, with noise at one FIT coordinate standard deviation. Noise acts on descriptors and unknown graph-node seed/text inputs; observed graph nodes, topology and donor data remain fixed. The old predictor generates targets on these same synthetic inputs. Synthetic examples carry no observed-response labels. HOLD/TUNE query features, targets and oracle predictions are absent from optimizer steps.

The objective is

\[
L=\tfrac12(L_{\mathrm{query,real}}+L_{\mathrm{query,syn}})
+\tfrac12(\mathrm{KL}_{\mathrm{real}}+\mathrm{KL}_{\mathrm{syn}})
+\tfrac{\lambda_h}{2}(L_{\mathrm{hint,real}}+L_{\mathrm{hint,syn}}),
\]

where query loss is cosine-direction loss and KL is \(\mathrm{KL}(\pi_{\mathrm{old}}\Vert\pi_{\mathrm{new}})\). This student phase has no observed-response reconstruction loss or matrix-change penalty. KL weight stays 1.

| Total epochs | Hint weight | Student/GNN and scorer learning rate |
|---|---:|---:|
| 1–32 | 1 | 0.001 |
| 33–64 | 1 | 0.0003 |
| 65–96 | 1 | 0.0001 |
| 97–128 | 10 | 0.0003 |
| 129–160 | 10 | 0.0001 |

AdamW uses encoder weight decay 1e-4, scorer weight decay 0, real batch 128 and gradient norm clip 5. At epoch 96, each trajectory resumes its own weights, optimizer moments and both random-generator states. No fresh restart or old trained learner loading occurs there.

## Paired final phase

At epoch 96 the first initialization reached 0.580124, but the second reached only 0.579167. The initial recipe therefore failed its second-initialization check. A FIT-only feature-coverage diagnosis found full-rank descriptor blocks and no nearly constant coordinates. We kept augmentation unchanged and tested stronger representation matching on both trajectories.

Both comparison endpoints were fixed at epoch 160 before this final run. Intermediate checkpoints are diagnostic.

| Total epoch | First initialization HOLD | Second initialization HOLD |
|---|---:|---:|
| 96 | 0.580123887535 | 0.579167195339 |
| 104 | 0.580042104325 | 0.579473060589 |
| 112 | 0.580018946459 | 0.579671387998 |
| 128 | 0.580256594006 | 0.580083677379 |
| 160 | 0.580274956326 | 0.580069086898 |

The final phase changed hint weight, learning rate and training duration together. It does not isolate the effect of raising hint weight alone. The second initialization's highest intermediate score was 0.580083677379 at epoch 128; the comparison above uses its fixed epoch 160 endpoint 0.580069086898.

For the selected first model, HOLD donor KL from the original fell from 0.006409 at epoch 96 to 0.000570 at epoch 160, and mean top 10 donor overlap rose from 0.9363 to 0.9773. These are post-training diagnostics, not HOLD supervision. The observed behavior is successful function preservation.

## What inference now computes

The GraphStudent consumes Family64+PPI112+original spectralG64, retaining the original KNN/PPI graph and GenePT inputs. It outputs a normalized 128D query. Query128 and Family64 are concatenated into 192 dimensions. Each donor similarly concatenates its fixed teacher key128 and Family64. A single learned full 192x192 matrix transforms both sides; transformed vectors are normalized, compared by cosine, and divided by a learned positive temperature.

Softmax weights retrieve a convex combination of the 1427 FIT donors' raw 210D coefficient vectors. The existing 210-to5000 decoder, response gain 1.1 and control-shift ridge penalty 1e6 complete the prediction. The selected model has 206211 trainable parameters and temperature 0.11153292655944824.

There is no separate fixed Family64 cosine logit, and the old predictor is absent during inference. Family64 remains an input, and family-based graph construction remains upstream. The old scoring prior also remains part of the distillation targets used during training.

## Earlier attempts

| Experiment | Fresh HOLD result | Interpretation |
|---|---:|---|
| Fixed KL 1, initial 24-epoch panel | 0.577762 | Fresh model remained below target |
| Stronger KL 3 / KL 10 | 0.577335 / 0.576469 | More KL alone did not close the gap |
| Aligned targets, orthogonal geometry, longer/staged training | Best 0.578355 | These changes were insufficient |
| Broad1 FIT synthetic distillation, epoch 96 | 0.579415 | Better function coverage helped |
| Broad1 plus hint weight 1, epoch 96 | 0.580124 / 0.579167 | First initialization passed; second failed |
| Paired hint weight 10 finish, epoch 160 | 0.580275 / 0.580069 | Both tested initializations preserve 0.58 |

Earlier rows summarize their reported development results, not a matched factorial comparison. Full records: [initial fresh panel](../metric_fresh_20260927/RESULTS.md), [stronger KL](../metric_fresh_strong_20260927/RESULTS.md), [aligned targets](../metric_aligned_fresh_20260927/RESULTS.md), [broad distillation](../metric_broad_fresh_20260927/RESULTS.md), [hints](../metric_hint_fresh_20260927/RESULTS.md), and [second initialization](../metric_hint_confirm_20260927/RESULTS.md).

## Reproduction and receipt

- Executed source: `6d731f28fae82dc194d83865e4928edb5210f953`.
- [Successful GitHub run 36365316161](https://github.com/pvd232/rico-rebuild/actions/runs/36365316161).
- Factory: `rico.experiments.direct_mil_metric_hint_finish.make_model`, with `architecture="dense_orthogonal"` and `initialization="fresh"`. Load the checkpoint's `state_dict`, then call `eval()`.
- Candidate checkpoint: `experiments/direct_mil_metric_hint_finish/36365316161-1/checkpoints/seed1_hints10_e160.pt`.
- SHA256: `6758ad846fe100c37dc2a7ffbe9828c1dd8616880be09469ba0cc73b23a51639`.
- `selected/student.pt` is an identical copy of this candidate, verified by SHA256.
- ViperCloud revision: `d24a349646604c6e05b13f1e42014fa6bcedbcad6fe29022e9f0f77d842d37f5`.
- Cloud prefix: `experiments/direct_mil_metric_hint_finish/36365316161-1/`.
- All 116 cloud files verified, totaling 415780763 bytes.

All 11 final-panel checkpoints replayed in a fresh process with maximum error 0.0. Verification covered the original baseline, targets, hints, initializations and continuation state. Hook/no-hook prediction parity and zero-hint loss/parameter-gradient parity were exact. Source, inputs, initialization states, optimizer continuations, readout artifacts and hashes are pinned in the receipt and manifest.

The inherited `comparison_contract.json` records low-level context/input parity against the earlier KL control; its text describing changed scope belongs to that ancestor experiment. This final phase's scope is defined by [protocol.json](protocol.json) and [fresh_candidate.json](fresh_candidate.json).
