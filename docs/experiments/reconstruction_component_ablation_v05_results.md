# Fixed-ridge reconstruction: adapter versus response-graph attribution

## Executed experiment

Run `36081364056` completed successfully on the NVIDIA L4 at source commit `9cf50caa42d141de3387e82bffd148bb49714c8f`. Job `107903832452` trained the component ablation and then ran a fresh Python verification process. Measurements below are transcribed from the `COMPONENT_ARM`, `COMPONENT_FINAL`, and `COMPONENT_VERIFIED` logs, not estimated results.

Implementation: `src/rico/experiments/reconstruction_component_ablation_v05.py`. Workflow: `.github/workflows/reconstruction-component-ablation-v05.yml`. Work remains on `paper/knn-ppi-joint-identity-v05`; no accepted-model promotion or change to the accepted branch occurred.

## Question and controlled comparison

The preceding study, run `36080426527`, improved TUNE by training the Hopfield adapter and PPI-spectral Response64 refiner under reconstruction supervision while retaining grouped-ridge identity. This experiment isolates which component needs to adapt.

For each seed, all four arms start from that preceding study's identical `baseline.pt` adapter and `graph.pt` refiner, before its joint reconstruction updates. The factorial arms are: neither component updates; adapter only updates; graph only updates; both update. All arms retain the graph in their forward pathway. Thus adapter-only does not mean graph-free, and the experiment does not measure the effect of deleting the graph.

Ridge identity, the control model, response basis, observed FIT Response64, coefficient and gene readout values, shift predictor, graph neighbors and weights are fixed. KNN retains k=16 and temperature 0.18. The graph remains four-neighbor PPI-spectral cosine with positive-similarity power 0.35 and a two-step residual update. There are 1,427 FIT, 357 TUNE, and 273 prior-only HOLD identities; graph context contains 2,057 nodes and 8,228 stored directed neighbor entries. No new feature, selector, graph relation or prior is introduced.

Each trainable arm gets 90 updates of normalized coefficient MSE plus 0.05 times correlation loss. Normalization is the mean FIT coefficient variance. AdamW settings are learning rate 0.0002, weight decay 0.001, fused=True, and global gradient norm cap 5. No update actually required gradient clipping, so differential clipping did not confound this comparison. Training retrieval temperature is 0.041.

The same pseudo-held-out FIT masks are reused across paired arms, hiding 285 of 1,427 FIT rows per update. Hidden responses are excluded before constructing every seed and donor bank, and only support rows are clamped. In graph-only training, gradients pass through the frozen adapter's input computation; adapter parameter gradients remain absent. The original limitations remain: frozen supervised upstream ridge/control/basis artifacts are not refitted within each episode. This is response-memory exclusion, not full pipeline cross-fitting.

Checkpoint selection is unchanged: epochs 0, 1, 10, 20, ..., 90 and the inherited four temperature regimes with top-k 400/800/1200/1600 capped to the available bank. Selection is TUNE only. HOLD response arrays were not decoded or scored.

## TUNE results

Seeds are 123457, 123458 and 123459 in that order. Canonical denotes seed 123457. Means and population standard deviations are across each seed's TUNE-selected configuration.

| Configuration | Canonical TUNE | Three-seed mean | Seed std | Selected update epochs |
|---|---:|---:|---:|---|
| Accepted frozen baseline, replayed | 0.3383180797100067 | 0.3380656838417053 | 0.00017847794683410268 | Original 90,70,40 |
| Shared warm start; adapter and graph frozen | 0.33831340074539185 | 0.3380486269791921 | 0.0003561665447630222 | 0,0,0 |
| Adapter-only reconstruction updates | 0.34221151471138 | 0.34236900011698407 | 0.0002753169988890687 | 50,1,1 |
| Graph-only reconstruction updates | 0.33842048048973083 | 0.33810903628667194 | 0.0003523728771785559 | 90,90,90 |
| Joint adapter and graph updates | 0.3421742022037506 | 0.3423566321531932 | 0.0002831606695695056 | 50,1,1 |

The adapter-only per-seed scores are 0.34221151471138, 0.34275612235069275 and 0.3421393632888794. Graph-only scores are 0.33842048048973083, 0.3382902145385742 and 0.3376164138317108. Joint scores are 0.3421742022037506, 0.34275656938552856 and 0.3421391248703003.

Relative to the shared warm start, adapter-only gains approximately +0.004320, graph-only +0.000060, and joint +0.004308. Joint minus adapter-only is approximately -0.000012. Adapter-only versus the accepted frozen baseline gains approximately +0.004303. The accepted baseline and the shared warm start are shown separately because their graph-refined descriptor artifacts differ slightly; they must not be silently interchanged as references.

The joint arm reproduces the preceding study's selected epoch, retrieval configuration, score, adapter tensors and graph tensors exactly for all three seeds. This is a reproduction of that result, not a newly shifted baseline.

## Attribution and inference-policy check

Under this reconstruction recipe, adapting the Hopfield adapter accounts for essentially all of the incremental TUNE gain. Updating the graph alongside it gives no additional mean gain. This does not invalidate the graph as a fixed response-imputation component: the graph is present in every factorial arm, and the previous graph-versus-KNN-only comparison answered a different question.

Freezing each seed's inference policy to the warm start's selected top-k and temperature regime, while keeping each arm's already selected checkpoint, gives approximately +0.004278 for adapter-only over warm start, +0.000060 for graph-only, and +0.004266 for joint. Joint minus adapter-only remains approximately -0.000012. Thus the attribution does not depend on changing inference top-k or temperature regime after adaptation. This fixed-policy diagnostic does not remove checkpoint selection on TUNE.

A paired bootstrap over 357 TUNE perturbations after averaging the per-perturbation scores across seeds gives the following descriptive conditional intervals:

| Contrast | Mean paired delta | Conditional 95% interval |
|---|---:|---|
| Adapter-only minus warm start | +0.004320392 | [+0.001739056, +0.006939796] |
| Graph-only minus warm start | +0.000060413 | [-0.000163937, +0.000275993] |
| Joint minus adapter-only | -0.000012366 | [-0.000027342, +0.000002278] |
| Adapter-only minus accepted baseline | +0.004303311 | [+0.001598192, +0.006982632] |

These are conditional on selected models, not selection-adjusted confidence intervals and not independent HOLD evidence. Tiny discrepancies between aggregate-score subtraction and paired-vector means are floating-point reduction effects.

All graph-only arms select the last tested update, epoch 90. Therefore this run does not establish that graph optimization has converged or that another graph-specific optimization budget could never help. It establishes that, at the matched settings used to explain the previous gain, extra graph adaptation is not necessary. Adapter-only and joint select epochs 50,1,1, so sustained improvement with extended fine-tuning is also not established.

## Verification and artifacts

The frozen adapter and graph components remain tensor-identical whenever their updates are disabled, at both the selected and final training state. Every requested trainable component had nonzero gradients and nonzero parameter updates. All paired masks have identical per-seed hashes. All frozen input tensors retain their original digests; ridge identity digest is `33e4c3c013b3b97664b9c7250087d59bc5f544f733cc5b8245de0d4ed3460bfd`.

The actual-data masked-label poison test again gives exactly zero output change. NumPy versus torch KNN RMSE remains 7.112652866680946e-08. The fresh verification process checked 12 input digests, 45 output digests, identical reconstructed graph/normalization arrays, and replayed all 12 factorial checkpoints using their stored selected inference configuration without rerunning model selection. Scores replay within 1e-7 and saved Response64 arrays match. Verification also confirms the source checkpoint and code receipts.

Experiment outputs: `/home/machina/rico-controlstate-stopping-experiment/reconstruction_component_ablation_v05/36081364056`.

GitHub Actions artifact: `10841049592`, name `reconstruction-component-ablation-v05-36081364056`, 51 files, 19,592,372 bytes, ZIP SHA256 `d78819a2947eee7632a51ece966253e4c5f72f27aeb0c1f53c8088ea2562d3ab`. The artifact includes source/input receipts, checkpoint tensors, TUNE score vectors, Response64 arrays, histories, gradient checks, and `verification/verified_receipt.json`.

Training receipt SHA256: `9ecf4d236bf460757b0b179c37a8771a021e936caa18f64a51b35a57411e278f`. Summary SHA256: `9fc06ac095a0ceb4193efd92effb363517ea6795ce29580cd95e95e275060ae4`. Completed training log SHA256: `e711b6e294d93c2e4c08056ab8fad94e8fadc058f80d4367306f63277e5321d9`. The log is hashed only after its writer exits. Training process elapsed 16.17 seconds; peak allocated GPU tensor memory was 235,962,368 bytes (not total device residency).

## Decision supported by this experiment

Retain grouped-ridge identity and the frozen KNN-to-PPI-spectral response refiner. Reconstruction fine-tuning of the downstream Hopfield adapter is the simpler candidate supported by this ablation. This respects the supplied v0.5 Addendum A separation of canonical perturbation identity from the Hopfield-specific adapter. No claim is made that the canonical identity representation itself improved, that graph deletion is harmless, or that HOLD performance has improved. No HOLD evaluation or promotion was performed.
