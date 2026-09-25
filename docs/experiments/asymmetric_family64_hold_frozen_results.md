# Frozen HOLD evaluation: stabilized asymmetric Family64 cross-fitting

## Execution and scope

GitHub Actions run `36086388239`, job `107919126270`, completed successfully on the self-hosted L4. Executed source commit: `3a31d2ce12aa13cf23787690919a05f40f98cad3`. Evaluation code: `src/rico/experiments/asymmetric_family64_hold_frozen.py`. Workflow: `.github/workflows/asymmetric-family64-hold-frozen.yml`.

This report transcribes the completed `HOLD_FROZEN`, `HOLD_PREDICTIONS_FROZEN`, `FROZEN_HOLD_ROW`, `FROZEN_HOLD_SUMMARY`, and `FROZEN_HOLD_VERIFIED` logs. There was no training, checkpoint search, inference-parameter search, normalization-floor search, or promotion in this run.

The evaluated model is the single shared-encoder asymmetric-input model: query `[0;0;Family64]`, key `[0;observed Response64;Family64]`. It is not the separate-key/query-head experiment or the three-block query model. Control is used only for the predicted gene shift. All nine models use the same FIT matched-response values and predicted-control shift ridge with penalty 0.1. Scoring uses all 273 HOLD perturbations and the existing 5000-gene global-control Pearson-delta surface.

The original asymmetric model and its two replication checkpoints come from run `36084977206`, which exactly reproduced the historical canonical checkpoint of run `36057834028`. Stabilized cross-fitting and the matched bank controls come from run `36085871325`. The latter differ only in Family64 regression/scaling cross-fitting: both training arms exclude the query fold from the donor bank. All inference uses the full FIT donor bank.

## Why the preceding runs did not report HOLD

The cross-fitting and normalization-stabilization studies were explicitly configured as TUNE-only diagnostic/training comparisons. They established which checkpoints to evaluate and removed a documented numerical pathology before a final comparison. The missing HOLD values were uncomputed, not unavailable because of GitHub Actions access. This evaluation closes that comparison using the already selected models without another optimization step.

## Frozen checkpoints

All checkpoints and inference settings were selected on deployment-routed TUNE in the earlier runs. No choice below was made using the new HOLD scores.

| Model | Seed | Epoch | Top-k | Regime |
|---|---:|---:|---:|---|
| Original asymmetric | 123457 | 60 | 1200 | adaptive_moderate |
| Original asymmetric | 123458 | 40 | 400 | adaptive_moderate |
| Original asymmetric | 123459 | 40 | 1600, capped to FIT count | fixed_040 |
| Matched bank control | 123457 | 60 | 800 | adaptive_moderate |
| Matched bank control | 123458 | 40 | 400 | adaptive_moderate |
| Matched bank control | 123459 | 40 | 1600, capped to FIT count | fixed_040 |
| Stabilized cross-fitting | 123457 | 90 | 400 | fixed_040 |
| Stabilized cross-fitting | 123458 | 60 | 400 | fixed_040 |
| Stabilized cross-fitting | 123459 | 90 | 600 | fixed_040 |

## Measured results

Canonical means seed 123457. Three-seed means average separately scored models, not ensemble predictions.

| Model | Canonical TUNE | Mean TUNE | Canonical HOLD | Mean HOLD |
|---|---:|---:|---:|---:|
| Original asymmetric | 0.33413437008857727 | 0.33368146419525146 | 0.5707383155822754 | 0.5706992745399475 |
| Matched bank control | 0.3339219391345978 | 0.33349740505218506 | 0.569430947303772 | 0.5697674552599589 |
| Stabilized cross-fitting | 0.33548787236213684 | 0.3349473277727763 | 0.5670116543769836 | 0.5664623379707336 |

The canonical original asymmetric HOLD reproduces its historical score exactly: `0.5707383155822754`. The deterioration is not accompanied by a baseline shift.

| Seed | Original asymmetric HOLD | Matched bank control HOLD | Stabilized cross-fitting HOLD |
|---|---:|---:|---:|
| 123457 | 0.5707383155822754 | 0.569430947303772 | 0.5670116543769836 |
| 123458 | 0.5717051029205322 | 0.570827066898346 | 0.5677507519721985 |
| 123459 | 0.5696544051170349 | 0.5690443515777588 | 0.5646246075630188 |

Stabilized cross-fitting is lower in all three seeds than both the original asymmetric model and the matched bank control. Its mean paired HOLD change is approximately **-0.004237 versus the original** and **-0.003305 versus the matched control**. By contrast, its mean TUNE change was positive, approximately +0.001266 versus the original and +0.001450 versus the matched control.

The bank restriction alone also lowers HOLD: approximately -0.000932 versus the original. Thus the cross-fitting loss is not explained solely by the smaller training donor bank; the matched control accounts for that intervention.

## Uncertainty and interpretation

A paired bootstrap of 10000 HOLD-perturbation resamples averages each perturbation's score across the three fixed optimization seeds before resampling. Its conditional 95% interval is [-0.009253758, +0.000498030] for stabilized cross-fitting minus original, and [-0.008457084, +0.001527448] versus the matched control. These intervals include zero. They are conditional on these models and do not quantify uncertainty over independent fold partitions, datasets, or prior rounds of model development.

The result does not support promotion of this cross-fitting recipe. A small TUNE gain did not transfer to this HOLD benchmark, despite removing the identified normalization explosion. This does not establish that cross-fitting is generally harmful, that the variance-floor repair is harmful, or that the full supervised pipeline is fold-independent. The study cross-fits Family64 regression and normalization while conditioning on a frozen full-FIT response coordinate system.

The normalization repair itself was not separately isolated on HOLD in this evaluation: no legacy-cross-fit HOLD arm was added. The preceding TUNE comparison showed only an approximately 0.000010 mean effect of that repair, while resolving the HMGB1 descriptor explosion. These are distinct engineering and predictive conclusions.

The accepted three-block model is a separate reference. Its previously verified canonical HOLD is 0.5728094577789307 and three-seed mean is 0.5737000107765198 (see `adapter_only_hold_once_v05_results.md`). Those values were not newly rescored in this run. Neither the original asymmetric model nor this cross-fitted candidate has displaced that accepted baseline.

HOLD has appeared in earlier project development. Freezing this evaluation prevents new within-run checkpoint/hyperparameter selection on HOLD but does not make the dataset an untouched test set. A publication-level independence claim requires a genuinely separate evaluation protocol.

## Verification

The run froze nine model-file hashes, tensor hashes, and TUNE-selected policies, together with source artifact and code hashes. It reconstructed the stabilized full-FIT ridge using the already frozen target64 and normalizer policy, checked that its FIT predictions and normalizer reproduce saved artifacts, and applied that identical mapping to HOLD priors. No HOLD prior statistics or response labels fitted this mapping.

All TUNE score vectors replayed within 1e-7. All nine 273-by-5000 HOLD prediction matrices were saved and hashed before the scoring process opened the observed array `global_delta_hold`. The first scoring process checked the historical canonical HOLD result.

A fresh verification process rebuilt the inference inputs, replayed all nine prediction matrices exactly, and checked the scores with an independent NumPy float64 Pearson implementation to within 5e-7 per perturbation. The verifier reread HOLD truth solely to recompute fixed scores; it made no model selection. Thirteen input hashes and the source checkpoints/receipts were verified. The accepted model and original artifacts were not overwritten.

## Saved artifacts

Branch: `paper/asymmetric-family64-oof`.

Runner directory: `/home/machina/rico-controlstate-stopping-experiment/asymmetric_family64_hold_frozen/36086388239`.

Actions artifact: `10843549726`, named `asymmetric-family64-hold-frozen-36086388239`, 27 files, 52242355 ZIP bytes.

Artifact ZIP SHA256: `4046f90bc84abe0ef88a0f29a36eb9a00a8ed506714a497596bc9f3e6b96de58`.

Freeze SHA256: `8d00873621962dd94d29c0b0d866a72030cacdf52fffdf9aebcc0a6c1a062b98`.

Prediction manifest SHA256: `88b0896cc754698a5b487a4371d59c8fc809d77a5b31b33bd99370ac711b3abc`.

Summary SHA256: `8dd9fc3aacaefba94acb0132938f549e9287ca049da478bd3bf172d196320d90`.

The artifact contains fixed input/selection manifests, original and stabilized inference Family64, predicted shift, all nine prediction matrices, TUNE/HOLD score vectors, aggregate results, logs, and independent verification receipt. Model checkpoints remain at their immutable source-run paths and are bound by hashes.
