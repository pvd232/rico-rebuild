# Shared decoder: full matched comparison and checkpoint diagnosis

**Completed, negative predictive result. This candidate is not a successful replacement.**

Subsequent [pressure diagnostics and a short correction check](../decoder_pressure_v1/RESULTS.md) separate common attenuation from unequal response-component weights. Unequal weighting explains the larger measured harm; preserving the inherited linear map prevents the immediate decoder-only loss in three-update training. Biological improvement remains unestablished.

[Training Actions](https://github.com/pvd232/rico-rebuild/actions/runs/36732345022) · [checkpoint diagnostics](https://github.com/pvd232/rico-rebuild/actions/runs/36734127915) · [figure and checksum job](https://github.com/pvd232/rico-rebuild/actions/runs/36736088494) · [checkpoint receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_full_v1/github_receipt.json)

## What changed and what stayed active

The model now mixes all 210 retrieved response-factor/gene-basis products and all 13 mechanistic activity channels in a shared 64-unit representation, followed by paired SiLU and one expression output map. It does not accept a finished baseline prediction as its only baseline feature, and has no output skip. The whole backbone and mechanism train jointly.

The reviewed AG region encoders, evidence features, occupancy/cis gates and relations remain active. The typed mechanism graph also retains Reactome process/reaction structure, CORUM/MitoCarta memberships, acquired OmniPath signaling and complexes, mapped GO-CAM links, K562 baseline eCLIP targets, Reactome RNA-product targets and witnessed stress chains. See [implementation scope](../MECHANISTIC_HETEROGRAPH.md) and [source registry](../../../../../archive/reports/direct_mil_gap/regulatory_priors/source_registry.json). This decoder experiment does not complete missing Complex Portal/Metabo imports or establish context-specific causality.

Both input blocks have unit aggregate energy on a fixed 128-query FIT input calibration batch. Initial mechanism influence is 50% of inherited response RMS, with no response labels used for calibration. Both decoder projection spectral norms are bounded at 1.5; AG evidence maps remain bounded at 1. Family64 is unchanged and Joung-free; no external knockdown response profiles were added. Teacher alignment stays at 1.

## Fixed full comparison

All three arms completed 16 continuation epochs, 224 updates each, using all 1,703 FIT interventions each epoch. Initial parameters and training/donor-hiding streams match. Backbone learning rates continue at 0.0003 then 0.0001; new parameters use 0.001 then 0.0003. The endpoint was fixed before training.

The disabled-input arm has the same new decoder and zeros the mechanism during training. It controls added decoder capacity. The historical heterogeneous result below is a reference checkpoint and was not retrained in this run.

| Model | TUNE | HOLD |
|---|---:|---:|
| Historical heterogeneous reference | 0.662508 | 0.618853 |
| New decoder, mechanism disabled during training | 0.651165 | 0.606043 |
| Real mechanistic evidence | 0.647338 | 0.603002 |
| Coverage/scale-matched shuffled targets | 0.648638 | 0.604136 |

Correct evidence loses to shuffled evidence by 0.001301 TUNE and 0.001134 HOLD. This single-seed comparison does not demonstrate useful biological information from the added branch. Covered and uncovered groups both favor the shuffled arm; the [comparison record](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_full_v1/comparison.json) gives counts and scores. Structural coverage remains 1,039/1,703 FIT, 62/82 TUNE and 192/272 HOLD.

![FIT, TUNE and HOLD training curves](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_full_v1/training_curves.png)

The real arm first recovers from the deliberately large initial mechanism disturbance: HOLD rises from 0.567121 at initialization to 0.613556 after epoch 1, then declines to 0.603002 while the fixed FIT monitor improves from 0.429474 to 0.447619. Real and shuffled curves track closely. The disabled-input control also improves FIT while losing held-out accuracy, so the failure is not confined to biological evidence assignment.

## What the saved checkpoints isolate

These interventions change evaluation only; none is a newly trained successful model. The real-arm backbone is held fixed in each diagnostic.

| Real-arm checkpoint intervention | FIT monitor | TUNE | HOLD |
|---|---:|---:|---:|
| Full trained decoder | 0.447619 | 0.647338 | 0.603002 |
| Disable mechanism only | 0.447909 | 0.647689 | 0.603295 |
| Restore inherited linear factor gains to 1 | 0.427495 | 0.662198 | 0.616886 |
| Replace new decoder with inherited factor sum | 0.427988 | 0.662782 | 0.617235 |
| Keep decoder linear part only | 0.447459 | 0.645366 | 0.600913 |
| Disable original AG backbone message relations | 0.444727 | 0.646657 | 0.604560 |

The gain-only intervention retains the learned mechanism, backbone and nonlinear terms. It restores just the linear coefficient multiplying each inherited response factor. It recovers 97.5% of the HOLD improvement obtained by replacing the whole new decoder. Removing the mechanism alone improves HOLD by only 0.000294.

The exact paired-SiLU identity separates linear and nonlinear contributions:

`w+ SiLU(h) + w- SiLU(-h) = 0.5 (w+ - w-) h + 0.5 (w+ + w-) h tanh(h/2)`.

All inherited factor gains initialize at 1. Their final medians are 0.514554 for real evidence, 0.355197 for disabled input, and 0.476071 for shuffled evidence. The inherited factor readout already applies a response multiplier of 2. The learned decoder therefore largely undoes that response calibration. Removing nonlinear terms does not restore accuracy; it makes HOLD slightly worse. This supports linear response attenuation as the dominant measured decoder failure.

The mechanism was not forced to remain tiny: it started at 50% of fixed FIT calibration RMS and remained at 26.96% after the three-update integration check. By the full endpoint its removal changes predictions by only 1.4225% of that fixed RMS. Joint training suppresses its influence. Substantial initialization was insufficient to make correct evidence useful.

The original AG-relations intervention disables the four AG backbone relation operators. Separate AG-derived terminal targets in the activity graph remain active; this is not a complete removal of every AG-derived input.

## Interpretation and next decision

The observed failure is more specific than generic overfitting: optimization prefers attenuating the inherited response factors on FIT, while that attenuation damages TUNE and HOLD. Restoring gains reverses that tradeoff at the saved checkpoint. This identifies a parameter-level failure mechanism; it does not yet establish why the training distribution/objective rewards it.

The new decoder receives direct gradients only from the evaluated expression loss. Coefficient, reconstruction and teacher-alignment losses still affect the shared backbone, but do not directly supervise these decoder maps. Thus teacher alignment cannot be the direct gradient source of the decoder's shrinkage; its indirect role is unresolved. Alignment remained fixed, so this experiment is not a distillation ablation.

Before another full run, isolate the response-calibration pressure under the exact training and evaluation readouts, including control shifts and donor hiding. Test whether a gain-preserving parameterization or a corrected training objective prevents this measured failure while retaining a joint mechanism representation. Do not claim that a post-hoc gain reset validates the mechanism: correct evidence must still outperform its matched null after training. Another larger initial mechanism amplitude is not supported by this result.

## Execution and reproducibility

Experiment runtime was 37.24 minutes across all arms. Peak allocated CUDA memory was 12.65 GB. Maximum gradient norm was 0.394963, with 0 clipped steps. The GPU integration check passed, model/activity state remained on CUDA, and all saved model scores replayed within 3e-7. There was no numerical instability explaining the loss of accuracy.

Training code: [9f0c816](https://github.com/pvd232/rico-rebuild/commit/9f0c8166d0fbf3ffd18b6f41ad437f99bd80d233). Diagnostic code: [c3a75bd](https://github.com/pvd232/rico-rebuild/commit/c3a75bdc79a4a9f88dc80e8a28327961f881dc58). Graph SHA256: `bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5`.

[Raw training and loss history](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_full_v1/full_training.json) · [decoder factor gains](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_full_v1/decoder_parameter_diagnostics.json) · [checkpoint intervention records](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_full_v1/diagnostics_from_action_log.json) · [model hashes, artifact URLs and provenance](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_decoder_full_v1/github_receipt.json).

The first full launch was stopped to repair result retention: a preflight sensitivity gate had incorrectly also applied at the final endpoint. The replacement records learned suppression as a valid negative outcome; model equations and the fixed training protocol did not change. See [scope and integration history](../SHARED_MECHANISM_DECODER.md).

Checkpoint hashes were independently verified on the Actions runner, not by downloading the full model archive to the assistant workstation. The linked artifacts contain original reports, per-perturbation arrays and saved models. Committed JSON/PNG were recovered from the successful report log; diagnostic rows were recovered from the independent diagnostic log. Actions artifacts have 30-day retention.

These are one-seed development results. HOLD has been repeatedly inspected and is not an untouched final paper benchmark. No ablated checkpoint has been promoted, and no further full sweep was launched after this negative result.
