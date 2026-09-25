# Frozen adapter-only candidate: final HOLD evaluation

## Execution

Run `36082064636` completed successfully on the NVIDIA L4 at commit `04efdc933ace69dc6df66001528f92b9e9bd15f1`. Job `107905971187` performed preparation, one HOLD-scoring pass, verification, and artifact upload. Results below are measured values from `HOLD_PREPARED`, `HOLD_FINAL`, and `HOLD_VERIFIED`, not forecasts.

The first attempt, `36081821113`, stopped before HOLD scoring because the evaluator requested `perts_hold` from Family64, whose field is `perts_hold_proxy`. Read-only ZIP-member audit `36082031202` confirmed this schema and that the scoring lock had not been created. The evaluator was corrected without altering any checkpoint, feature value, or inference setting. The successful run explicitly compared all nine checkpoint records against the failed attempt's saved freeze manifest and required them to be identical.

Work remains on `paper/knn-ppi-joint-identity-v05`. No accepted-model branch or input artifact was overwritten. No promotion was performed.

## Frozen decision

The candidate is the adapter-only reconstruction arm selected on TUNE in component-ablation run `36081364056`. Its primary seed remains the previously designated canonical seed 123457. Seeds 123458 and 123459 are prespecified replications, not alternatives selected using HOLD.

| Seed | Reconstruction update epoch selected on TUNE | Retrieval top-k | Temperature regime |
|---|---:|---:|---|
| 123457 | 50 | 1600, capped to the 1427-row FIT bank | adaptive_current |
| 123458 | 1 | 1200 | adaptive_moderate |
| 123459 | 1 | 1200 | adaptive_moderate |

Grouped-ridge identity and the existing KNN-to-PPI-spectral Response64 refiner remain fixed. Only the adapter had been updated in the earlier training run. This evaluation performed zero optimizer updates and no checkpoint, seed, temperature, top-k, graph, or correction selection.

Two references were prespecified: the accepted frozen baseline using its original descriptor artifact and TUNE-selected policy, and the shared frozen warm start used by the component ablation. These references differ slightly and are reported separately.

There are 273 HOLD perturbations and 5000 scored response genes. All models use the same frozen FIT response bank and the same prior-predicted HOLD control shift, with ridge penalty 0.1. The metric is the existing global-control log1p CP10K Pearson-delta scoring surface. Three-seed means below are averages of separately scored models, not prediction-ensemble scores.

## Measured HOLD results

| Configuration | Canonical HOLD | Three-seed mean HOLD | Population seed standard deviation |
|---|---:|---:|---:|
| Accepted frozen baseline | 0.5728094577789307 | 0.5737000107765198 | 0.0010770974270434407 |
| Shared frozen warm start | 0.5734431743621826 | 0.5740192532539368 | 0.0006550390627302081 |
| Adapter-only reconstruction candidate | 0.5633361339569092 | 0.5706565181414286 | 0.005274330467549297 |

The accepted canonical baseline exactly reproduces the calibrated reference `0.5728094577789307`: the difference is zero. The negative candidate result is not accompanied by a changed reference baseline.

| Seed | Accepted baseline HOLD | Shared warm-start HOLD | Adapter-only HOLD |
|---|---:|---:|---:|
| 123457 | 0.5728094577789307 | 0.5734431743621826 | 0.5633361339569092 |
| 123458 | 0.5730750560760498 | 0.5736790299415588 | 0.5730770230293274 |
| 123459 | 0.5752155184745789 | 0.5749355554580688 | 0.5755563974380493 |

Against the accepted baseline, the mean paired HOLD change is -0.003043455551196486; the canonical change is -0.009473254255977743. The other two paired seed changes are +0.0000020372549126491007 and +0.00034085034747563655. Tiny differences from subtracting aggregate float32 means reflect reduction order.

Against the shared warm start, the mean paired HOLD change is -0.0033627246140919727; per-seed changes are -0.010106993255788808, -0.0006019963624660308, and +0.0006208157759789213.

The prespecified paired bootstrap, with 10000 resamples of HOLD perturbations after averaging per-perturbation scores across seeds, gives a conditional 95% interval of [-0.006767974149376626, 0.00036762092951972154] against the accepted baseline. Against the shared warm start it gives [-0.0071566350431164, 0.00001531434980199256]. These descriptive intervals include zero and do not establish a general population-level decrement. They also do not account for earlier developmental reuse of this HOLD split.

## Interpretation

The TUNE improvement does not transfer reliably to HOLD. TUNE means were 0.3380656838417053 for the accepted baseline and 0.34236900011698407 for the adapter-only candidate; HOLD means reverse the direction, 0.5737000107765198 versus 0.5706565181414286.

The canonical 50-update candidate accounts for most of the negative mean change. The two candidates selected at one update are approximately unchanged or slightly higher than their accepted-baseline counterparts, but one is below its shared warm start. This is an observation about the prespecified models, not permission to select a new epoch or seed using HOLD. It does not demonstrate that switching to one-update fine-tuning would generalize reliably.

The prior component ablation still identifies the adapter as the source of the TUNE gain under that recipe. What fails here is its transfer to this HOLD comparison. These results do not establish the cause of the TUNE/HOLD discrepancy, nor do they invalidate the fixed biological graph as a response-imputation component. No additional graph or learned-identity candidate was evaluated on HOLD.

Retain the accepted model rather than promote this reconstruction-fine-tuning recipe. Any subsequent revision should be developed and selected without using these HOLD scores to choose seeds, epochs, or hyperparameters. The current HOLD has appeared in previous developmental studies and must not be represented as a pristine, never-inspected test split.

## Verification and provenance

Before observed HOLD truth was decoded, all checkpoint hashes and TUNE-selected policies were written to a freeze manifest. All nine complete prediction matrices were then saved and hashed. All nine TUNE configurations replayed within 1e-7, and their HOLD predictions reproduced exactly through fresh model instances. The graph state of every adapter-only checkpoint was verified to equal its shared warm start.

The scoring process decoded only the named observed array `global_delta_hold`, once, after verifying the immutable prediction manifest. Its typed-array hash matched the frozen target metadata, and both perturbation and response-gene axes matched. The existing float32 Pearson implementation and an independent float64 calculation differed by at most 2.0376537179789267e-07 per perturbation.

The final verification process checked source/input and prediction hashes, all nine saved score vectors, and their aggregate means without decoding observed HOLD truth again. It confirmed canonical reference parity. No optimizer, selection, or promotion occurred.

Source component receipt SHA256: `9ecf4d236bf460757b0b179c37a8771a021e936caa18f64a51b35a57411e278f`.

Supplied v0.5 specification SHA256: `51a18fe7b5f5a3baa484b2fb1e8620acb2ce6ca3576bd3c3c352e012b7af2ec2`. The spec distinguishes canonical Perturbation Identity from the downstream Hopfield adapter and assigns HOLD to final reporting after choices are frozen. This experiment evaluates the previously agreed adapter extension, not the main text's AlphaGenome/binary-PPI identity encoder.

Final freeze manifest SHA256: `7867f2682aa424ba2464abb1ead09263b1da3d5abb23fdedd000f4c3750bcf6b`.

Prediction manifest SHA256: `fa1387a197c920b9e4091374fb6426c45ebfd8cc453b96124eebd942c809e674`.

HOLD truth typed-array SHA256: `94a1c8d9c4cd0f89a1a3bd0d074fdba1daa177bfccdf3533a9d5f6af8e18cdc4`.

Summary SHA256: `01221a3e96cf4bfbbe5880d3baa60f5eacc0442f53f5bf97bb554b417569e125`.

Evaluation code: `src/rico/experiments/adapter_only_hold_once_v05.py`.

Outputs: `/home/machina/rico-controlstate-stopping-experiment/adapter_only_hold_once_v05/36082064636`.

GitHub Actions artifact: `10842660290`, name `adapter-only-hold-once-v05-36082064636`, containing 29 files and 51853513 ZIP bytes. ZIP SHA256: `1ffc81352e72bce6bc52dad2caf82522582ab71a17dab6547e609b2ff85b2e3c`. Includes frozen predictions, per-perturbation scores, input/selection manifests, TUNE replay checks, logs, and `verified_receipt.json`. Original training checkpoints remain in the source studies and are bound by their hashes.
