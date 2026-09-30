# Frozen-checkpoint reliance screen

All tests completed in 31.84 seconds on the L4. No training or checkpoint
selection was performed. The three saved final-epoch checkpoints use seed
123460. Typed-model predictions replayed exactly; the heterogeneous baseline
replayed within 7.16e-7 per predicted value. Restoring every intervention
reproduced the initial predictions exactly. Raw results, hashes and gradients
are in `checkpoint_reliance.json`; the executable is
`tools/probe_regulatory_checkpoint_reliance.py`.

| Saved model / intervention | TUNE PD | HOLD PD | HOLD change from same checkpoint |
| --- | ---: | ---: | ---: |
| Earlier heterogeneous baseline | 0.662508 | 0.618853 | — |
| Baseline, entire graph input removed | 0.658873 | 0.614589 | -0.004263 |
| Regulatory, distillation on | 0.662340 | 0.618188 | — |
| On, regulatory relations disabled | 0.661989 | 0.618872 | +0.000684 |
| On, AG profiles shuffled | 0.660817 | 0.618385 | +0.000197 |
| On, region binding branch shuffled | 0.661058 | 0.618100 | -0.000088 |
| Regulatory, distillation off | 0.665356 | 0.614423 | — |
| Off, regulatory relations disabled | 0.664934 | 0.616230 | +0.001807 |
| Off, AG profiles shuffled | 0.663994 | 0.616189 | +0.001765 |
| Off, region binding branch shuffled | 0.664875 | 0.615522 | +0.001098 |

Disabling the new regulatory relations improves HOLD for both saved models,
while reducing TUNE. Shuffling their AG profile assignments also improves
HOLD. These results support a failure to generalize the learned regulatory
contribution. They do not establish that regulatory biology is uninformative.
The older model does benefit from its complete graph input: removing that
input costs 0.004263 HOLD. This is a broader intervention than removing only
the added regulatory relations, so the magnitudes are not matched estimates
of the relative information in each graph.

The distillation-on model with regulatory relations disabled reaches 0.618872,
essentially the earlier baseline's 0.618853. The distillation-off model remains
below it at 0.616230. Removing alignment changes the rest of the trained model
as well, and the regulatory branch alone does not explain that remaining gap.

## Readout gradients

The deterministic probe uses 128 FIT perturbations, evaluation mode, no identity
noise or random donor hiding, and exact self-response exclusion. It compares
the training readout (gain1, ridge10000, temperature1) with the evaluated
readout formula (gain2, ridge100, temperature0.975), using the archived FIT
ridge100 shifts. Both weighted losses retain the gene-correlation coefficient
0.2 and the same reliability weights. The actual unweighted Pearson metric is
also differentiated. These are local FIT diagnostics, not HOLD training.

| Gradient diagnostic | Heterogeneous | Distillation on | Distillation off |
| --- | ---: | ---: | ---: |
| Training/evaluated readout cosine, all parameters | 0.996133 | 0.996205 | 0.995831 |
| Training/evaluated readout cosine, binding encoder | — | 0.987981 | 0.995534 |
| Training/evaluated readout cosine, occupancy head | — | 0.997062 | 0.747483 |
| Teacher/evaluated weighted gene-loss cosine, cis head | — | 0.982698 | 0.698080 |
| Teacher/evaluated weighted gene-loss cosine, binding encoder | — | 0.193507 | 0.406437 |

At the endpoint, the readout mismatch barely changes the aggregate gradient
direction. It is a weaker leading explanation for these checkpoints, though
the off model's occupancy head has a noticeable local change. Earlier
training behavior remains untested by this endpoint probe.

With distillation on, teacher alignment has 14.43 times the binding-encoder
gradient norm and 14.09 times the cis-head norm of the evaluated weighted
gene loss. Its cis-head direction is strongly aligned at this endpoint,
rather than showing the opposing direction observed early in training. The
teacher gradient recorded for the off model is a hypothetical unit-weight
diagnostic; that loss had zero weight during its training.

## The 9792-to-32 binding bottleneck

The region encoder flattens 306 binding channels, 16 bins, and two views
(element and context): 306 x 16 x 2 = 9792 inputs. Its first operation is a
learned affine projection to 32 coordinates, followed by SiLU and LayerNorm.
This is 306:1 compression. The linear map has rank at most 32 and a nullspace
of dimension at least 9760; downstream nonlinearities cannot recover changes
that lie in that nullspace. Information is necessarily discarded. Whether the
discarded directions matter for the response-prediction task is unknown.

The binding-only shuffle changes exactly the binding inputs to this region
encoder while retaining ATAC, histone, measured features and the separate
regulator-specific occupancy-gate inputs. It reduces TUNE in both checkpoints
but provides almost no HOLD benefit with distillation on, and the original
binding assignments are harmful on mean HOLD with distillation off. Thus the
retained binding representation is used, without convincing HOLD utility in
this screen. The test cannot measure useful information already lost by the
projection. The separate occupancy path also carries binding evidence, so
the 32-dimensional region block is not the entire binding interface.

A matched 32-versus-128 width comparison, or a structured per-regulator
encoder, would address this hypothesis. It requires training and was not
launched in this quick checkpoint screen. Input variance retained or raw
feature reconstruction alone would not establish preservation of useful
biological signal; prediction under a controlled comparison is needed.

## Intervention boundaries

- Regulatory removal disables all four added relation directions in both
  layers; remaining relation weights renormalize. Other learned weights stay
  fixed. Reference execution supports these masks.
- AG shuffling jointly permutes element/context region profiles. Occupancy
  element/context bundles are independently permuted within regulator,
  retaining regulator identity and availability patterns. Measured region
  evidence, cis features and graph topology remain fixed, including topology
  originally discovered using AG binding.
- One shared permutation seed (20260930) is used for the two checkpoints.
  There is no permutation search or favorable-result selection.
- These single-seed, fixed-checkpoint interventions measure reliance under
  perturbed inputs. They do not establish statistical significance, optimal
  retrained performance, or biological causality. HOLD is now diagnostic
  evidence and should not be treated as untouched confirmation for revisions
  chosen from these results.
