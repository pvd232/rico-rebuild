# Frozen warmer-softmax donor-source retest

Completed Actions run `36356509411`, source commit `d1c4cd5`. Eighteen fresh fits: three donor information sources, two frozen split protocols, three seeds, 180 updates each. The accepted warmer-softmax presets are unchanged.

## Matched experiment

Query inputs remain [0,0,Family64]. Observed-effect and matched-control arms use [0,R64,0] donor inputs. Each source receives its own FIT-fitted decoded-white projection and standardization; the decoder is fixed within each split. The identity-only comparator explicitly uses [0,0,Family64], with no coefficient block. It is not an all-zero donor bank.

All arms retain the observed-effect KL teacher, measured matched-response donor values, frozen numerical KL+MSE weights, training temperature0.065, teacher multiplier1.4, shift scale1.0, architecture and optimizer. Numerical MSE coefficients stay402.59780088224966 on original and363.24571337811034 on expanded across all sources. Initial source-dependent gradient ratios are diagnostics, not separately retuned losses.

Original matched-control coefficients are authenticated against response_target_bundle.npz; expanded coefficients project actual saved OT control means with the historical centered-decoder ridge1e-3 map. No predicted shift or observed validation control is substituted. Source identity is explicit in checkpoint metadata and source_contract.json.

## Results

| Protocol | Donor source | Mean validation PD | Canonical HOLD/TEST PD | Mean HOLD/TEST PD |
|---|---|---:|---:|---:|
| original | Observed effect (frozen reference) | 0.339678213 | 0.569783742 | 0.569913020 |
| original | Matched-control baseline | 0.335696323 | 0.563024455 | 0.565210673 |
| original | Identity only (donor Family64 restored) | 0.341614581 | 0.568557476 | 0.568859686 |
| expanded | Observed effect (frozen reference) | 0.641199144 | 0.595914155 | 0.595236871 |
| expanded | Matched-control baseline | 0.636163047 | 0.587748522 | 0.588371499 |
| expanded | Identity only (donor Family64 restored) | 0.636771343 | 0.591193009 | 0.589084452 |

## Paired source differences

original, matched_control minus observed: mean validation -0.003981889; mean test -0.004702347; test changes by seed [-0.006759287090415955, -0.0030972662271858686, -0.004250488032485067].

original, identity_only minus observed: mean validation +0.001936368; mean test -0.001053334; test changes by seed [-0.0012262663988645839, -0.0008078872964624173, -0.0011258488851745296].

expanded, matched_control minus observed: mean validation -0.005036097; mean test -0.006865373; test changes by seed [-0.008165633005703166, -0.006157704158690991, -0.006272780750918527].

expanded, identity_only minus observed: mean validation -0.004427800; mean test -0.006152419; test changes by seed [-0.0047211459654504795, -0.007400909524008847, -0.006335201555957792].

## Interpretation boundary

This is a source-only numeric-objective comparison. Checkpoint/policy choices follow each existing validation grid; every arm is reported and none is automatically promoted due to microscopic validation differences. Both cohorts froze checkpoint choices before reading new test targets. Current historical exposure remains developmental; this is not independent untouched-test confirmation.

The original1427/357/273 and expanded1703/82/272 memberships are unchanged. The latter already uses the released82 validation perturbations. We do not splice those82 into the original protocol, because22 overlap original HOLD. Scores use the canonical RICO CP10K/global-control assay, not native TxPert preprocessing.

An analytical full-bank-mean-plus-predicted-shift control is preserved in each cohort paired.json. It represents donor keys with no distinguishing information; arbitrary top-k tie breaking is not used.

## Verification and provenance

All six observed-source controls reproduce the frozen model weights, selected policies and predictions exactly. All36 selected validation/test matrices and their FIT-fitted source transforms replayed exactly in a separate verification process. The full epoch0-180 loss/gradient records, control-source arrays, checkpoints and paired per-perturbation scores are archived. Viper snapshot `699b16d6a3b3d98f97928435a958f022318cfc4294db45388e5b6783748f8b83` contains 189 verified files.

Compact result receipts: `provenance/response_objective/frozen_source_retest/results/`. The workflow also uploads the compact summary, replay verification and Viper manifest to GitHub. Full results remain in Viper. The frozen warmer-softmax receipt was not modified.

## Conclusion

For this frozen stack, observed-effect donor keys score above both alternatives
on HOLD/TEST in every seed on both protocols. Matched-control minus observed
mean test is -0.004702347 on original and -0.006865373 on expanded. Identity-only
minus observed is -0.001053334 and -0.006152419 respectively. Original TUNE ranks
identity-only above observed by0.001936368, whereas expanded validation and both
test means favor observed. This reinforces the adopted observed-key recipe;
we are not switching to identity-only on a small original-TUNE increase.

These are bounded results for fixed numerical losses, not proof that no separately
tuned control-key model can improve. The clean source substitution is observed
versus actual matched-control keys; identity-only additionally changes donor input
routing by design. All outcomes are retained. No new source-specific loss tuning,
partition migration, or model promotion was performed.

Actions run36356509411 completed successfully, including native GitHub artifact
upload10943849253 (14,223 bytes). Twenty-five tests passed on the L4 (21 focused
plus4 existing invariant tests), and local scoped Ruff/Pyright passed. The downloaded
summary and replay-verification hashes match the Viper manifest. Current frozen
preset SHA256 remains6c0520e2fc1f25f8cf7b0115551ca9713d8fe4943c2ee29d79e3d57018e2345f.
