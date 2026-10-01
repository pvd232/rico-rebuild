# FIT routing readout repair: results

## Decision

**The specified readout-access and sparse-support gate passes.** All 81,808 optional edges now have a nonzero direct projection into the shared expression readout. After three integration updates, 56.62% of active-source candidate edges are exactly pruned, 97.35% of dense-supported FIT identities remain covered, and the optional-transmission field changes predictions by 4.37% of the fixed FIT-reference RMS. The new connection to non-process states is functional: removing it changes fixed-monitor predictions by 2.10% of the reference RMS.

This establishes an operable, bounded path with real sparse support. It does **not** establish an accuracy advantage from entmax: equally sharpened softmax produces almost the same predictions. The added readout is a material capacity change with supervised FIT initialization. A future accuracy comparison must give every appropriate control the same connected readout and initialization policy. No new TUNE/HOLD predictions were computed in this experiment.

## What changed

The original terminal route, process U/V, AG context and heterogeneous retrieval backbone remain active. A new state-to-program matrix reads the activity difference between routed and optional-disabled rollouts across all 38,178 states. Its field joins the existing nonlinear expression decoder and has an independent 25% reference-RMS upper bound. Known edge signs, required-component minima and stress masks remain unchanged; the null suppresses transmission before readout.

The added W has 4,886,784 parameters; the shared scorer has 3,558 and the new decoder column/gain adds 65. Only 11,430 state coordinates had FIT contrast support at initialization. The other 26,748 use a shared fallback mean within their state kind. Thus 100% structural readout access does not imply that every edge or state is exercised on FIT. Existing process predictions are retained when the new field is disabled.

The support-only calibration selected inverse temperature beta=999.5. The fixed 128-identity calibration mask had 42,139 active-source candidates and retained 49.999% positive gates. The scorer's near ties required strong sharpening. The new decoder gain reached its upper bound: the requested 5% monitor influence attained **4.557%**, inside the initializer's existing 4–6% acceptance range. Actual achieved influence is reported below; it was not silently relabeled as 5%.

## All-FIT support, coverage and influence

These results cover every one of the 1,703 FIT identities. Candidate counts restrict to multi-edge pools with nonzero source activity in the dense beta=1 reference rollout. Exact-zero counts use p=0, not a rounded display threshold.

| Measurement | Initialized | After three updates |
|---|---:|---:|
| Optional edges with nonzero destination readout | 81,808 / 81,808 | 81,808 / 81,808 |
| Exact-zero query/edge pairs, all edges | 47,607,399 / 139,319,024 | 53,579,854 / 139,319,024 |
| Active-source candidates pruned | 778,149 / 1,437,348 | 815,890 / 1,441,004 |
| Active-source pruning fraction | 54.14% | **56.62%** |
| Dense-supported identities retained | 969 / 980 | **954 / 980** |
| Identity-set retention | 98.88% | **97.35%** |
| Identities with prediction influence >1e-6 reference RMS | 947 | 949 |
| Mean null probability, all query/pool pairs | 43.97% | 46.50% |
| Aggregate prediction influence / reference RMS | 4.3703% | **4.3680%** |
| Maximum per-query prediction influence | 7.6593% | 7.6619% |
| All-null field maximum absolute error | 0 | 0 |
| Maximum simplex error | 1.79e-6 | 1.85e-6 |
| Maximum recurrent contraction bound | 0.41484 | 0.41519 |

A separate reconstruction verified identity-set intersection: the initialized sparse set loses 11 of the 980 dense-supported identities and gains none; the integrated set loses 26 and gains none. This corrects the initial audit's count-ratio implementation to the intended set-retention criterion; both endpoints pass the stricter interpretation. The remaining 723 FIT identities lack measurable dense optional contrast under these membership seeds. They retain the model's original prediction paths.

The global edge count overstates how much mass is removed. Pruned edges carry **4.43% initially and 4.61% after integration** of potential absolute optional message mass, measured before probability weighting using the dense reference states. Product-related transmissions dominate actual message mass. After integration, the candidate pruning fractions are 55.20% for positive OmniPath, 67.18% for negative OmniPath, 39.08% for GO-CAM activity translation, 67.08% for product-state activity, 73.07% for product-to-activator and 79.47% for product-to-inhibitor. All relation-level counts and masses are in the audit JSON files.

## Which connections actually affect prediction?

The follow-up attribution uses the fixed 128 FIT monitor and the saved integrated checkpoint. Each row changes one component while keeping the trained readout fixed. It is a sensitivity measurement; the interventions were not separately trained, and nonlinear effects are not additive.

| Intervention | Prediction RMS difference / FIT reference |
|---|---:|
| Disable entire new routed field | 4.5067% |
| Remove non-process states from the new readout | **2.1028%** |
| Remove process states from the new readout | 3.5471% |
| Permute gates within the declared strata | 2.2571% |
| Replace entmax by softmax at beta=1 | 1.1509% |
| Replace entmax by softmax at the same beta=999.5 | **0.00338%** |

The non-process intervention confirms that the access repair does more than add another process-only field. The strongest newly accessible relation is product-state-to-activity: disabling it changes predictions by 1.8662% of the reference. Product-to-activator and product-to-inhibitor remain substantial at 2.8020% and 2.0704%. Collision and mitochondrial engagement contribute 0.1491% and 0.1769% on this monitor.

OmniPath and GO-CAM remain weak despite structural access: positive/negative OmniPath changes are only 0.00203%/0.000755%; the largest GO-CAM change is 0.0000626%, with several effectively zero. It would be incorrect to conclude that all biological priors now contribute meaningfully. Likewise, the near equivalence to equally sharpened softmax means that exact zeros alone have not supplied an observable predictive advantage. No sparse kernel acceleration is claimed.

## Gradients, depth and integration

Both before and after integration, deployed gene-loss gradients reach W, the original U/V, backbone, AG context, query/key scorer, relation/evidence/seed weights and null bias. Router gradient norm changes from 2.60e-5 to 4.50e-5; null-bias norm changes from 2.21e-8 to 2.96e-8. These pass the frozen gates, but null gradients remain small and beta changes parameter scaling, so comparison of raw norms with v1 is not an effect-size claim. After integration, W gradient norm is .00513, U .01297, V .00327, AG context 3.64e-5 and backbone .03103.

Depth **four** is required under the declared joint tolerances. At initialization, depth two has only 6.91e-6 reference-RMS prediction error but **44.28% router-gradient error** relative to depth twelve; after integration its router-gradient error is .955%. Depth four reduces those gradient errors to .0307% and .00969%. Its state-contrast relative error is about 4.0e-7 and prediction error about 2.2e-8 reference units. The old depth-two conclusion therefore does not transfer to this readout.

All three full-objective updates completed with the inherited Adam history, teacher alignment 1 and AG active. Every intended parameter group changed. Gradient norms were .2154, .2295 and .2124; no clipping occurred. Post-update worst-case contraction bounds were .41494, .41506 and .41519. Training took **8.81 seconds**; full-objective forward/backward times were about .77–.96 / 1.82–1.85 seconds per 128-identity batch. The total loss differs across the three different batches and should not be interpreted as a same-data learning curve.

Peak allocated memory was **12.16 GiB** in the depth-gradient diagnostic and 11.62 GiB in training. Successful stage body durations were 29.62–48.19 seconds; every executable invocation completed under its 90-second shell cap on the L4; the longest measured command-to-next-step interval was 55.03 seconds. Numerical state stayed on CUDA within stages. Saving, hashing and JSON/per-identity exports occur at diagnostic boundaries.

## FIT scores and replay

| All 1,703 FIT identities | Initialized | Integrated |
|---|---:|---:|
| Connected sparse model | 0.435786267 | 0.438020651 |
| Added optional field disabled | 0.434158240 | 0.435946682 |
| Softmax, same beta and fixed W | 0.435786320 | 0.438020149 |
| Permuted entmax, fixed W | 0.435372063 | 0.437488769 |

These are FIT fitting/sensitivity scores, with W initialized from all FIT responses. They do not estimate held-out performance or isolate the benefit of sparsity. The tiny integrated sparse-minus-softmax difference is +5.02e-7. See `ALL_SCORES.md` for every monitor intervention, including relation cuts. TUNE and HOLD were not evaluated.

The zero-gain expanded predictor replays the parent on its original FIT monitor with maximum prediction error 7.45e-9. Separately reconstructed original channels have maximum absolute error 1.91e-6 under relative/absolute float32 tolerances. Final independent all-FIT checkpoint replay has maximum per-identity Pearson-delta discrepancies of 4.27e-10 initially and 3.55e-10 after integration.

## Execution receipts and limitations

- Protocol/code introduction: `915ae0b71f27feba54f6d1858bb123883412e327`.
- [Correctness run 36806505526](https://github.com/pvd232/rico-rebuild/actions/runs/36806505526): 27 tests passed.
- [Calibration run 36807077136](https://github.com/pvd232/rico-rebuild/actions/runs/36807077136), source `41d37397e6f4939ad09d01007df51c46fd183a56`: calibration completed; initialization stopped on an over-strict absolute tolerance for one near-zero float32 value. No training occurred.
- [Successful integration/replay run 36807417649](https://github.com/pvd232/rico-rebuild/actions/runs/36807417649), source `f1dda7d31cf6b5ed05db3ebfb722d20aed7bd4e3`: reused authenticated calibration, recorded roundoff, passed all stages.
- [Identity-set audit 36807818051](https://github.com/pvd232/rico-rebuild/actions/runs/36807818051), source `1f16fc47d8d6f04391c2c488a975a14609a41498`: zero updates.
- [Attribution audit 36808118745](https://github.com/pvd232/rico-rebuild/actions/runs/36808118745), source `acb291b5cb4cc4c16291197033defa750b314df0`: zero updates.

The first test push was cancelled by the shared workflow queue before a job started; the dedicated-path retry succeeded. The initializer's parity tolerance was changed from atol=1e-8 to 1e-7, keeping rtol=2e-6; the initial offending discrepancy was 3.82e-8. Successful stages and checkpoints were reused throughout. The protocol's scientific thresholds were retained.

`github_receipt.json` records source/run/job IDs, all inputs, checkpoint and artifact hashes, execution adjustments and file hashes. Actions artifacts retain checkpoints, per-identity arrays and logs for 30 days, through 2026-10-31; source and JSON receipts are permanent in the repository. The existing context loader authenticates all split files and builds response-independent split descriptors/control shifts, while this diagnostic materializes historical outcome tensors only for FIT. No TUNE/HOLD prediction or selection is performed. The parent and upstream learned assets are reused; this is not training the full pipeline from inputs.
