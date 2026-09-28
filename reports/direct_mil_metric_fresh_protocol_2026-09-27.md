# Stronger KL and fresh inference training, September 27, 2026

User-authorized bounded follow-up to run36360627277. The goal is to test stronger donor-distribution anchoring and whether the inference model can learn its retrieval geometry from random weights. This is not fresh training of the entire teacher/preprocessing system. The original production freeze and single-model policy remain unchanged.

## Six arms

| Arm | Initialization and scorer | KL | Epochs / evaluations |
|---|---|---|---|
| warm_rank8_kl3 | Original epoch17 student, original rank8 metric initialization | 3 | 8 / 1,2,4,8 |
| warm_rank8_kl10 | Same | 10 | 8 / 1,2,4,8 |
| warm_dense_kl1 | Original epoch17 student, full192x192 matrix initialized to original scorer | 1 | 8 / 1,2,4,8 |
| fresh_dense_kl0 | Random student, GNN and full192x192 matrix | 0 | 24 / 0,4,8,16,24 |
| fresh_dense_kl1 | Identical fresh weights and minibatches | 1 | 24 / 0,4,8,16,24 |
| fresh_dense_anneal | Identical fresh weights and minibatches | 1 then 0 | 24 / 0,4,8,16,24 |

Include the original frozen baseline:28 saved checkpoints total. The two rank8 arms exactly match the previous warm joint KL experiment except for KL strength. The warm dense arm is a capacity control. Fresh versus warm comparisons also differ in training duration and learning-rate schedule; they are practical feasibility tests, not a pure initialization-only causal ablation.

## Initialization and differentiable scope

Dense retrieval concatenates query128 and Family64, and donor teacher-key128 and Family64, applies one shared trainable192x192 matrix W, normalizes both outputs and computes cosine/learned positive temperature. There is no separate Family64 cosine logit. Teacher keys are fixed but the donor-side projection is live and receives gradients.

Warm W=diag(sqrt(5)*I128,2*I64), tau=1/9 exactly represents the original5*cos(query,key)+4*cos(family,family) scorer. Rank8 retains the preceding factorized implementation. Fresh W has independent N(0,1/192) entries with no5/4 block weights. Tau starts at1/9 and is learned. Every inference Linear module is reset with standard PyTorch random initialization, including all240 first-layer input columns, GNN message weights and GenePT projection. LayerNorm resets to its standard unit scale/zero bias. The GNN mixing logit starts N(0,.1). No trained student or GNN parameter is loaded for fresh arms. All three fresh arms share bit-identical initial states; a complete initial-state artifact is saved.

Frozen inputs: F+C FiLM teacher and its FIT keys, coefficient memory, descriptors, spectral graph topology and response seeds, predicted controls, decoder, gain1.1 and shift ridge1e6. The inherited graph FIT-root response exclusion applies. Family-based graph construction and the upstream descriptor cross-fitting limitations remain as before. Even the KL0 arm still uses Family64 inputs, the existing graph construction and response-teacher identity supervision; it is independent of the old scorer's weights/distributions in its optimization, not of all prior system design.

## Objective and schedules

Loss = raw coefficient MSE +0.2*(1-coefficient correlation) +1-cos(query128,teacher_key128) +lambda*KL(frozen FIT donor distribution || live distribution). No matrix penalty. The reference is generated once from the original epoch17 scorer, detached and self-excluded, and never refreshed. KL uses the same stable masked float64 implementation as the preceding experiment. Reference distributions are training artifacts only.

Warm arms: encoder LR1e-4, scorer LR1e-3. Fresh arms: both LR1e-3 for16 epochs, then both1e-4 for8 epochs. AdamW with encoder weight decay1e-4, scorer weight decay0, batch128, gradient clip5. Seed123460, fresh reset seed124267, minibatch seed123489. Annealed KL is1 through epoch8, declines linearly to0 at epoch16 and stays0 through24. Fixed KL and no-KL runs use identical learning-rate schedules.

## Gates and interpretation

Verify original baseline, warm initialization parity, previous control receipts and inputs, exact reference-bank regeneration, fresh initialization reproducibility, and that every fresh Linear weight differs from the trained parent. Check finite nonzero gradients through query and donor projection outputs, student, GNN message, GenePT projection, mixing parameter and temperature. Check zero FIT self-donor probabilities.

Save per-term FIT losses, raw KL, learning rates, HOLD/TUNE, donor overlap/variation/effective count, every checkpoint and predictions. Independently reload and replay all28 checkpoints and the reference/initialization artifacts in a new process. Publish and verify every ViperCloud artifact; no GitHub artifact upload because repository quota is exhausted.

HOLD remains the user's development ranking criterion, TUNE diagnostic. One seed, no independent-test claim, no ensembles, no mixing with another branch or scoring population. Strong KL may only preserve old behavior. A fresh fixed-KL model is still distilled from that behavior; annealing tests retention after removal, and KL0 tests learning without that scorer reference. Random initial matrices do not by themselves establish that all upstream priors have been learned from scratch.
