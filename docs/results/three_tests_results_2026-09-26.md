# Three sequential tests — 26 September 2026

Actions `36216794557` completed all three requested tests. Executed source: `8fd8e8dfb685080269ff32217f039772d9b1e271`. Eight matched 32-update initializations and two actual AdamW-state continuations to 128 total updates. No production promotion. All scores below are gene Pearson Delta, not coefficient correlation.

| Run | Selected update | TUNE gene PD | HOLD gene PD | Terminal HOLD gene PD |
|---|---:|---:|---:|---:|
| test1_legacy_original | 32 | 0.347273947 | 0.567981829 | 0.567981829 |
| test1_legacy_rebuilt_in | 32 | 0.349036118 | 0.568845977 | 0.568845977 |
| test1_legacy_rebuilt_oof | 32 | 0.346879042 | 0.563553740 | 0.563553740 |
| test1_graph_original | 32 | 0.323657390 | 0.541458471 | 0.541458471 |
| test1_graph_rebuilt_in | 32 | 0.323740107 | 0.541500468 | 0.541500468 |
| test1_graph_rebuilt_oof | 32 | 0.323726778 | 0.541658035 | 0.541658035 |
| test2_node_only_rebuilt_oof | 32 | 0.327652641 | 0.537983372 | 0.537983372 |
| test2_small8_rebuilt_oof | 32 | 0.313789976 | 0.516362491 | 0.516362491 |
| test3_legacy_rebuilt_oof | 67 | 0.348705422 | 0.568617487 | 0.564962917 |
| test3_graph_original | 34 | 0.323824802 | 0.541921531 | 0.514854843 |

## Interpretation

Test 1: the paired rebuilt K1 contrast loses 0.002157 TUNE and 0.005292 HOLD with out-of-fold inputs; the graph changes by -0.000013 TUNE and +0.000158 HOLD. The measured feature-estimation asymmetry is real, but repairing this descriptor-side path did not rescue graph prediction. Outer-fold control KL is approximately 0.25 on training rows and 0.51–0.59 on excluded rows.

Scope matters: all newly fitted prior normalization, response target rank64 projection, grouped ridge, output scaling and control-prediction parameters exclude the query fold. Every node/donor descriptor for that query comes from the same excluded-fold model. Teacher keys, its original Family64 conditioning, response/control target definitions, raw graph covariates and additive correction remain frozen. This is not end-to-end cross-fitting. Control training inside each outer fold still uses its own in-sample descriptors, not inner cross-fitting.

To avoid aligning independent fold-SVD axes using held-out labels, predicted rank64 responses are reconstructed in common210 coefficient axes. The reconstructed K1 input has 386 coordinates (210+112PPI+64controls) instead of historical240. The rebuilt in-sample comparator has the same386 inputs; its comparison to reconstructed OOF isolates exclusion under this recipe. This is not an exact Family64 cross-fit. The original240-input reference was also run separately.

Test 2: removing propagation but retaining adapter width gives higher TUNE (0.327653 vs0.323727) but lower HOLD (0.537983 vs0.541658). Narrowing adapters further gives 0.313790 TUNE/0.516362 HOLD. Capacity reduction is not a consistent rescue. These are nonlinear mappings, not a closed-form ridge baseline. All used the same no-AG features, controls, teacher, scorer, loss and32-update budget.

Test 3: TUNE selected the OOF reconstructed K1 for extension; the original-controls graph was also extended. The K1's selected HOLD improves0.563554 to0.568617, at update67. The graph peaks at34 with0.541922, then falls to0.514855 at128. Both continuations restore model, optimizer and random state; both0–32 histories remain exactly unchanged. The old joint-study checkpoints lacked optimizer state, so they were not described as resumed. The OOF graph and small mapping were not independently extended.

## Checks and limits

A vectorized late readout avoids allocation of off-target zeros. Its fixed16-row identity comparison differs by at most2.086e-6, below1e-5. A held-target-change fixture gives exactly unchanged rebuilt descriptor values. Finite losses/gradients and complete scalar histories were checked. These focused checks do not constitute independent full replay certification or broad test-suite approval. One unused import was removed before the passing syntax/basic-lint checks and launch.

The graph with original controls reproduces the previous32-update score within4.1e-8 TUNE and2.4e-8 HOLD. Its FIT-versus-TUNE PD gradient cosine changes+0.763 to-0.058 to-0.078 at updates0/32/128. OOF does not restore alignment at32 (-0.062). These are local raw-gradient diagnostics, not AdamW-update attributions.

One seed, fixed budgets and repeatedly observed developmental HOLD limit inference. All selections and extension decisions used TUNE only. The approximately0.575 prior reference used a different input recipe/budget and multiple seeds; it remains a reference, not a matched causal contrast here. Keep that established K1 model; no graph or joint-teacher promotion follows.

## Evidence

[All results](../../archive/reports/three_tests/36216794557/results.json), [policy](../../archive/reports/three_tests/36216794557/policy.json), [fold audit](../../archive/reports/three_tests/36216794557/crossfit_audit.json), [TUNE-only extension selection](../../archive/reports/three_tests/36216794557/test2_selection.json), [continuation history check](../../archive/reports/three_tests/36216794557/history_continuation_check.json).

Model/Adam states and feature-fold tensors remain on the dedicated L4 in `/home/machina/rico-controlstate-stopping-experiment/three_tests/36216794557-1`. Compact observations and per-perturbation scores are preserved in the run directory. No verified Viper checkpoint publication is claimed.
