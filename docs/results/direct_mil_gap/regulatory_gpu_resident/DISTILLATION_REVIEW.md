# What the completed negative comparison establishes

Both reviewed runs completed all 16 epochs. The negative result is a HOLD
regression when removing the teacher-alignment loss, not an execution failure.

| Matched typed graph | TUNE PD | HOLD PD |
| --- | ---: | ---: |
| Distillation weight 1, run 36673106677 | 0.662340 | 0.618188 |
| Distillation weight 0, run 36673391364 | 0.665356 | 0.614423 |
| Off minus on | +0.003017 | -0.003765 |

The older regulatory pilot (36666594835) had HOLD 0.618363. The reviewed typed
model with distillation was essentially flat against that result (-0.000175).
This comparison to the older pilot changes more than distillation: the typed
architecture and element/context evidence also changed. It cannot isolate the
incremental value of AlphaGenome or regulatory message passing.

## Distillation and the existing routes around the regulatory branch

For a FIT perturbation i, the frozen teacher supplies a response embedding
`t_i` in 128 dimensions from observed cell-response inputs and biological/control
context. The current saved bank is loaded from `teacher_cell_farthest192/keys.npz`.
The student constructs `q_i` from biological identity and the query's graph,
without using that query's observed response as an inference input. With
normalized FIT reliability weight `w_i`, the implemented penalty is

\[
L_{\rm distill}=\lambda |B|^{-1}\sum_{i\in B}w_i
\left(1-\cos\left(q_i,\operatorname{stopgrad}(t_i)\right)\right).
\]

The experiment sets lambda to 1 or 0. This is direct latent-vector cosine
matching, not class-logit KL distillation. It acts before the learned retrieval
metric. The teacher is fixed and receives no gradient from this penalty.

The full objective contains coefficient MSE (0.1), gene-Pearson loss (0.2), this
alignment term (1 or 0), full-FIT variable-projection reconstruction (0.1), and
the learned metric's Gram penalty (0.1 with its defined normalization).
Reliability weighting applies as recorded in the source recipe.

Three mechanisms must be distinguished:

1. **Alignment supervision.** The teacher supplies a training target. This does
   not supply a TUNE/HOLD query's observed response at inference. It can favor
   representations that imitate the earlier teacher over new task-useful
   directions found by regulatory inputs.
2. **Teacher donor keys.** Retrieval still compares `q_i` to the frozen FIT
   teacher keys when lambda is zero. Softmax weights then average fixed FIT
   coefficient values. Removing alignment does not remove teacher dependence.
3. **Parallel identity routes.** The student begins with a direct affine map
   of identity plus a separate affine map of the graph output. Retrieval also
   concatenates biological identity with response embeddings before applying
   its learned metric. Prediction can therefore remain effective while relying
   little on the regulatory branch. Distillation does not create these routes,
   and disabling it does not remove them.

## Training curves and diagnostics

![Weighted FIT loss curves](../../../../archive/reports/direct_mil_gap/regulatory_gpu_resident/training_curves.png)

There are only final TUNE/HOLD scores, so these files do not identify an epoch
at which validation began degrading. The FIT losses decrease smoothly through
the learning-rate reduction at epoch 9.

| Weighted epoch-16 training loss | Distillation on | Distillation off |
| --- | ---: | ---: |
| Coefficient MSE | 0.0022551 | 0.0022758 |
| Gene-Pearson | 0.1002822 | 0.0981710 |
| Reconstruction | 0.0938662 | 0.0929316 |
| Teacher alignment | 0.2466390 | 0 |

Turning alignment off improves the FIT gene-Pearson and reconstruction terms
and TUNE, while worsening HOLD. This is consistent with loss of useful
regularization or a TUNE/HOLD difficulty mismatch. A single seed does not
separate those explanations or establish a statistically reliable effect.

The paired predictions sharpen that description: 158/272 HOLD perturbations
worsen and 114 improve, but the median change is only -0.000648. A tail of large
regressions drives much of the mean drop: ELP5 -0.1442, SPCS3 -0.1190, ZNF335
-0.1090, DDX52 -0.1006. HOLD response-magnitude quartiles have mean changes
-0.00586, +0.00044, -0.00472 and -0.00491 from weakest to strongest. This is not
confined to one response-strength stratum. TUNE has 43 improvements and 39
regressions, with a median change of just +0.000087 despite its positive mean.
These are descriptive slices of the existing final predictions, not a new
selection rule; details are in `negative_result_analysis.json`.

The training/evaluation readouts are also misaligned:

| Readout setting | Training | Reported inference |
| --- | ---: | ---: |
| Response gain | 1 | 2 |
| Control-shift ridge | 10,000 | 100 |
| Multiplier on learned retrieval temperature | 1 | 0.975 |

These settings come from `prediction_terms`, `current_predictions`, the current
`POLICY`, and the recorded protocol. They are shared by both arms, so this is not
an isolated explanation of the off-minus-on result. It is a concrete reason that
optimizing the current FIT gene-Pearson term need not optimize the reported
readout; objective alignment deserves review before attributing all disagreement
to graph biology or to teacher supervision.

The fixed 128-query diagnostic probe reports:

| Diagnostic | Epoch 1, on | Epoch 16, on | Epoch 16, off |
| --- | ---: | ---: | ---: |
| Cis-head teacher-gradient / gene-Pearson-gradient norm | 55.23 | 12.60 | 0 |
| Cosine: cis-head retrieval vs teacher gradients | -0.970 | +0.987 | Undefined (teacher gradient zero) |
| Mean captured regulatory gate | 1.030 | 1.915 | 1.461 |
| Captured gates outside [0.1, 1.9], full range (0,2) | 0% | 85.91% | 22.21% |
| Second-layer regulatory group share | — | 5.347% | 5.343% |

The early antagonism is transient; the completed run does not support describing
the cis gradients as persistently opposed. Alignment nevertheless dominates
many graph-parameter gradient norms at the endpoint. Gradient magnitude is not
itself a measure of harmful effect or predictive benefit.

Maximum training gradient norms were 0.50969 (on) and 0.03730 (off). Neither run
clipped a step or stopped for nonfinite gradients. All sampled regulatory input
modalities receive gradients. These data do not support numerical divergence
or a disconnected regulatory encoder as the explanation.

The graph also has nontrivial intermediate magnitude. In the final on-probe,
the second-layer weighted region-to-gene message RMS is 0.30789, versus 0.36135
for interaction and 0.68319 for DepMap. Off gives 0.24172 / 0.26934 / 0.41648.
These are pre-blend contribution magnitudes, not causal importance estimates.
The ~5.3% relation share cannot be read as ~5.3% of the output: raw message
amplitudes differ greatly between relation types.

## Ranked hypotheses and discriminating checks

| Hypothesis | Evidence and limit | Focused diagnostic |
| --- | --- | --- |
| The teacher supplies useful regularization, while TUNE favors a more flexible student | FIT gene-Pearson, reconstruction, and TUNE improve off; HOLD falls. One seed and final scores only. | Intermediate or decaying alignment weight, with a predeclared selection rule and fixed donor bank. |
| The training loss rewards a different readout from the evaluated predictor | Gain, shift ridge and temperature multiplier differ between training and inference; both arms share the mismatch. | Measure loss/gradient disagreement under the exact reported readout before changing the teacher penalty again. |
| Gates act increasingly as general gain rather than selective evidence | On-run mean 1.915 and 85.9% near limits. Encoder/value scales can also amplify messages. Saturation alone is not proof of useless gates. | Replace gates with a fixed common value or permute gate assignments at a saved checkpoint; compare output and PD changes. |
| Identity routes carry most useful prediction, so regulatory evidence is optional | Such routes are present in the equations; measured nonzero graph gradients/messages do not establish dependence. | Disable regulatory relations or shuffle AG profiles with all other weights fixed; then use matched retraining if needed to distinguish reliance from necessity. |
| Regulatory coverage or split composition limits transfer | HOLD has 5 tracked regulators and TUNE only 2. The off-run loss versus the older pilot is larger in that tiny subgroup. | Per-perturbation paired errors and coverage-stratified ablations; avoid conclusions based on 2–5 examples. |

The strongest defensible statement is that teacher alignment strongly directs
graph learning, and the architecture permits prediction without regulatory
evidence. The present comparison has not established that this is why regulatory
information fails to improve HOLD. The next causal check should measure reliance
on the regulatory evidence itself; simply deleting alignment changes a training
constraint while leaving the teacher-based retrieval system and identity routes
intact.

Source locations: `direct_mil_expanded_recovery.objective` and
`prediction_terms`; `TypedRegulatoryResponseCore`; `JointResponseCore.forward`;
`DirectIdentityMetricStudent.retrieve`; `BalancedIdentityMetricStudent.embed`;
`direct_mil_ag_relations.load_context`. Raw history and fixed-probe diagnostics
are saved in this directory. No new ablation result is implied by this review.
