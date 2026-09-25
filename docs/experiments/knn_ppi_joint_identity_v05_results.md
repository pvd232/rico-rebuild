# KNN to PPI-spectral response refinement: verified experiment

## Execution and source

Training run: `36080426527`, commit `03989631fc70f1775980b755007be01b635bd526`, completed successfully on the NVIDIA L4. Verification run: `36080612073`, commit `5fcbdce1f16f8228edce743cb4c0eb70b404e314`, completed successfully. Measurements below are transcribed from the `V05_FINAL` training log and `V05_VERIFIED` verification log, not proposed or estimated outcomes.

Work is isolated on `paper/knn-ppi-joint-identity-v05`, branched from `6906a21f8b5f033e4534e67f385fdf7845e28fd7`. The accepted-model branch and original input artifacts were not updated by this experiment.

The supplied specification is `Biologically_Grounded_Graph_Encoder_Design_Specification_v0.5.md`, SHA256 `51a18fe7b5f5a3baa484b2fb1e8620acb2ce6ca3576bd3c3c352e012b7af2ec2`. Its front matter still says version 0.4; the source was left unchanged. The experiment preserves Addendum A's separation between canonical Perturbation Identity and the downstream Hopfield adapter. It is the explicitly agreed response-refinement extension, not a literal implementation of the main text's AlphaGenome/binary-PPI V1.

## Fixed experimental boundary

There are 1,427 FIT perturbations, 357 TUNE perturbations, and 273 HOLD prior-only identities. The historical catalog actually contains 2,057 nodes, not the approximately 11,000-node context universe proposed in the broader specification. The graph has four PPI-spectral cosine neighbors per node, 8,228 stored directed neighbor entries, and positive-similarity power 0.35. Response seeds use Family64 cosine KNN with k=16 and temperature 0.18. The graph update has a learned 64-by-64 linear residual message, initial alpha 0.38, and two steps. One-step and two-step fixed controls were also evaluated.

The frozen control model, 64-dimensional response descriptor values, response basis, gene readout values, shift predictor, and graph topology were reused. The shift-ridge penalty remains 0.1. No basis or upstream control-state recomputation occurred. Four existing priors are used: gene_family (8,810 dimensions), ppi_spectral (128), grn_ppr_src (256), and corum (128). No AlphaGenome or new biological relation was added.

The calibrated baseline trains the existing Hopfield adapter for 90 epochs under the original donor-distribution KL objective. Graph pretraining uses 300 support-masked updates with Response64 MSE plus 0.05 times correlation loss. Joint runs start from the selected baseline adapter and graph checkpoint, then train for 90 updates under either donor KL or normalized coefficient MSE plus 0.05 times correlation loss. The latter normalization divides MSE by the FIT mean coordinate variance. Learned identity uses a zero-output-initialized residual added to standardized ridge identity, with residual penalty 0.01. The adapter and graph are trainable in both fixed-identity and learned-identity joint controls. The fixed identity is not an untrained downstream control.

Joint episodes hide 20% of FIT perturbations. Those rows are removed from every response donor bank before constructing any seed, and only support nodes are clamped. Memory keys use observed support Response64; hidden queries use retrieved/refined Response64. Identical seeds and episode sampling are used across paired arms. KNN membership is discrete; gradients flow through the selected cosine scores and softmax weights, not through a differentiable top-k subset operator.

All checkpoint and inference selection uses TUNE. The inference grid remains top-k 400/800/1200/1600, capped at the available bank size, with the four inherited temperature regimes. HOLD response arrays were not decoded or scored. External HOLD identities can appear as graph context, initialized only by FIT-response retrieval. Frozen supervised ridge/control/basis artifacts were not cross-fitted anew inside each episode: the exclusion guarantee is about response-memory information paths, not a claim of complete pipeline cross-fitting.

## Measured TUNE results

Seeds are 123457, 123458 and 123459, in that order. The mean and population standard deviation are across each seed's TUNE-selected configuration. Canonical means seed 123457. The canonical baseline exactly reproduces 0.3383180797100067, including epoch 90, adaptive_current, and top-k 1200.

| Arm | Canonical TUNE | Three-seed mean | Seed std |
|---|---:|---:|---:|
| Accepted frozen baseline | 0.338318080 | 0.338065684 | 0.000178478 |
| Ridge KNN only | 0.336695671 | 0.336625973 | 0.000085476 |
| Ridge KNN + fixed spectral graph, one step | 0.338305205 | 0.337894042 | 0.000583180 |
| Ridge KNN + fixed spectral graph, two steps | 0.338195384 | 0.337846110 | 0.000560217 |
| Ridge KNN + learned spectral graph, two steps | 0.338313401 | 0.338048627 | 0.000356167 |
| Joint training, fixed ridge identity, KL | 0.338313401 | 0.338505675 | 0.000290552 |
| Joint training, residual identity, KL | 0.338313401 | 0.338610361 | 0.000438534 |
| Joint training, fixed ridge identity, reconstruction | 0.342174202 | 0.342356632 | 0.000283161 |
| Joint training, residual identity, reconstruction | 0.342128396 | 0.342314074 | 0.000252001 |

The fixed-ridge reconstruction arm scores 0.3421742022037506, 0.34275656938552856 and 0.3421391248703003. The corresponding accepted baselines score 0.3383180797100067, 0.33793753385543823 and 0.337941437959671. The mean improvement is approximately +0.004291 TUNE.

The residual-identity reconstruction arm scores 0.3421283960342407, 0.34267035126686096 and 0.3421434760093689. Its mean is approximately 0.000043 below the matched fixed-ridge reconstruction arm. The experiment does not show added mean performance from making identity trainable.

The graph-only reconstruction of the historical operator improves over KNN alone by approximately +0.001423 on average, but essentially matches rather than exceeds the already graph-refined accepted baseline. These are different comparisons and must not be conflated.

## Learning-curve qualification

Every residual-identity reconstruction run selects epoch 1. At epoch 90, their best inference-grid TUNE scores are 0.32568883895874023, 0.32622987031936646 and 0.3271898627281189. This is evidence that continuing this particular joint identity optimization harms TUNE performance, not evidence of sustained improvement from nonlinear identity learning. The fixed-ridge reconstruction arm selects epochs 50, 1 and 1 respectively; its epoch-90 scores are 0.33877336978912354, 0.3423227369785309 and 0.3384067416191101.

Residual-identity KL selects epoch 0 for the first two seeds and epoch 1 for the third. An epoch-zero selection is the unchanged warm start, not a successful learned-identity update.

A paired bootstrap over the 357 TUNE perturbations, after averaging per-perturbation scores across seeds, gives a conditional 95% interval of [0.001583628, 0.006973315] for fixed-ridge reconstruction minus accepted baseline. The analogous residual-identity minus fixed-ridge reconstruction interval is [-0.001473593, 0.001463908]. These intervals are descriptive and conditional on TUNE-selected models; they are neither selection-adjusted confidence intervals nor independent HOLD evidence.

## Verification

Synthetic tests passed for exact ridge initialization, support clamping, historical fixed-update parity, nonzero gradients through identity-to-retrieval, zero gradients from masked responses, and invariance to poisoning masked response labels. On actual data, adding 10,000 to every masked response coordinate changes the corrected episode output by exactly zero. The rebuilt torch KNN versus historical numpy KNN has RMSE 7.112652866680946e-08.

The independent verification process checked all 12 input hashes and 54 non-log output hashes, reconstructed identical graph and normalization arrays, reloaded all 18 trained checkpoints (three baselines, three graph checkpoints, twelve joint checkpoints), and replayed every selected TUNE score within 1e-7. It also regenerated learned identities and Response64 estimates and matched the saved arrays.

The initial training receipt captured the streaming execution log before its final summary line. The verification receipt explicitly binds both that snapshot hash and the final log hash; no metric or checkpoint was changed. Final log SHA256: `e6f6f98bfd82ba7bfcf553f8732a76ce019e1d18af13bb3a088b774f3eeb6435`. Original training receipt SHA256: `2de28d13b77087e702919e81899151bc3ecb8afea8c9ba059413e772d123fff4`.

## Artifacts and interpretation

Training outputs are retained at `/home/machina/rico-controlstate-stopping-experiment/knn_ppi_joint_identity_v05/36080426527` and in GitHub Actions artifact `10841802250` (56 files, ZIP SHA256 `258afcd8c89ffb90c1c0a92cc772c3ed03c32454d9dba439d67c7f40d706ff07`). The completed verification receipt is at `/home/machina/rico-controlstate-stopping-experiment/knn_ppi_joint_identity_v05/verification-36080612073/verified_receipt.json` and in artifact `10841519651` (ZIP SHA256 `3e8d70ecf365b34e55a2ca0128e3e5e8ba3bbe61c37f46a640ac02bee7381347`).

Implementation files are `src/rico/domain/joint_identity_response.py` and `src/rico/experiments/joint_identity_response_v05.py`. These are standalone experimental workflows with explicit artifact receipts, not a claim of registration as native Viper stages. No model has been promoted and no new HOLD score is reported.

Interpretation: this experiment supports a TUNE improvement from the joint reconstruction-training configuration while retaining ridge identity. It does not establish that learned identity is better, that the graph is responsible for the incremental reconstruction gain, or that HOLD will improve. The next isolated comparison should retain ridge identity and distinguish adapter-only, graph-only, and joint adaptation under the same reconstruction loss before testing a new selector or adding relations.
