# Intervention numerical review

Verdict: **Approve the measurement-only localization probe; retain FAILED numerical replay and no model promotion.** Neither probe overrides a gate, changes a tolerance, trains a model, selects another checkpoint, or writes `verified: true`.

Reviewed all lines of `probe_localization.py` (81 lines, SHA-256 `cdb3d64ef4b0b3a7b99bda520cb782ce0866f02aa42d353f4a02cd0f74041336`) and `/tmp/intervention_replay_probe.py` (23 lines, SHA-256 `cd95873959352d2b4d0295294235227cf05e3e40e4a2ce16df993601c97da85c`). Both use the unchanged original model and panel and existing selected checkpoints. `py_compile` passed independently for both probes.

Also reviewed all 35 lines of the final `.github/workflows/direct-mil-intervention-archive.yml`, SHA-256 `4246940ae5d7fb4fa2c5aa4eab6969fbc9c0698db3b67c97aacc9e9eab42e6e9`, including the added copy of both diagnostic probe sources. **Approve this archival workflow.** The copied `experiment_status.json` was independently inspected: it explicitly retains `verified: false`, the failed unchanged `1e-5` replay gate, no production promotion and no further seeds. The workflow pins the dedicated runner and exact Git revision, preserves sources/reports and failure status, requires the completed localization report, and uploads the full run under `unverified-intervention-36191366962` with 30-day retention. It runs no training, changes no numerical gate and calls no verified-model publisher. Archive success must not be described as successful model verification.

The final `direct_mil_intervention_results_2026-09-25.md` was inspected against the saved measurements and reviewed protocol. It correctly reports the selected scores, uncertainty, restricted hypothesis, unequal historical update budgets, useful AG/graph dependence, retained replay failure and no promotion. Its archive-completion statement should be treated as fulfilled only after the archive workflow succeeds; no additional numerical investigation is required.

The original full-field replay tolerance remains `1e-5`. The recovery workflow failed on early FIT coefficients at `5.67436e-5`; this failure is not erased by subsequent descriptive measurements. No conclusion below qualifies the early model as numerically verified.

## Probe invariants

The replay probe loads the frozen selected checkpoints through the original provenance checks, compares saved predictions with a new prediction, then compares two predictions in one process. It records any exception from late diagnostics as an error, rather than converting it to approval.

The localization probe compares all basal context tensors twice, runs both early and late forward branches against the same context and the same selected checkpoint weights, and measures three full prediction calls. With its default `--arm early`, its late branch is an operation-localization control using early-trained weights, not a new evaluation of the trained late model. Report labels retain the selected checkpoint identity. It uses no optimizer or backward call. A state digest before and after records whether learned state changed. It saves source/runtime identities and a copy of the probe. Its paired uncertainty calculation reads the existing selected HOLD predictions and does not reselect models. The HOLD axes belong to the original validated scoring/prediction artifacts.

All writes are separate diagnostic archive/reports/code copies or late diagnostic outputs. Original training sources, checkpoint weights, saved unlesioned predictions, and TUNE freeze are retained. This review permits one final localization run, not further architecture reconstruction or a training sweep.

## Measurements independently read from saved reports

`replay_probe.json` records the following maxima over FIT/TUNE/HOLD:

| Comparison | Identity error | Coefficient error | Gene prediction error | Absolute Pearson Delta change |
|---|---:|---:|---:|---:|
| Early saved vs replay | 1.17749e-4 | 4.14848e-5 | 7.24196e-6 | 3.04663e-8 |
| Early within-process repeat | 1.09509e-4 | 4.05312e-5 | 6.95884e-6 | 3.10115e-8 |
| Late saved vs replay | 2.14577e-6 | 1.19209e-6 | 4.17233e-7 | 1.31840e-9 |
| Late within-process repeat | 2.26498e-6 | 1.43051e-6 | 4.47035e-7 | 4.21842e-9 |

The separately saved `late_numerical_closeout.json` records `same_context_exact: true` and `same_context_encode_max_error: 0.0`. Across its baseline-repeat, message-off and post-permutation baseline checks, maximum full-field deviation is `2.59280e-6` and maximum absolute Pearson Delta deviation is `4.47166e-9`. The late operation therefore passes its same-context exact no-op invariant, while the early full-field replay gate still fails.

The early within-process discrepancy is on the same scale as saved-versus-replay discrepancy. This supports runtime numerical variation as a contributor and argues against a checkpoint-only explanation; it does not establish the first differing kernel or rule out all other problems. Baseline subtraction, aggregation and normalization may amplify numerical variation, but that mechanism is not proven by these measurements alone.

The final `runtime_localization.json` was independently read after completion. Initial AG node embeddings, layer-zero relation gates and every layer-zero attention vector repeat exactly. The first observed difference is layer-zero `pre`, after the relation message branch, with maximum error `4.76837e-7`. The final basal graph differs by at most `9.53674e-7`. Holding the entire basal context fixed, repeated early encoding differs by at most `7.62939e-6`; the late branch repeats exactly. The parameter-state digest is unchanged. Runtime reports Torch `2.14.0+cu130`, CUDA `13.0`, deterministic algorithms enabled, TF32 disabled and highest float32 matmul precision. These observations localize the issue to the graph-message computation path; they do not isolate a particular dense transform, sparse reduction or CUDA kernel.

The paired descriptive HOLD bootstrap over 273 perturbations gives early-minus-late mean `-0.003612460845289404`, with interval `[-0.022575389444914565, 0.014164052172206983]`. It is conditional on one seed and selected checkpoints and excludes seed/selection uncertainty. It does not establish that early is inferior; this screen demonstrates no early advantage.

Pearson Delta variability is much smaller than the observed early-versus-late score gap, so the saved comparison can be reported descriptively with the numerical limitation stated. No precise-kernel attribution, bitwise reproducibility claim, successful original replay claim, statistically established inferiority, or production promotion is supported. The bounded numerical investigation is complete; no further probes are requested by this review.
