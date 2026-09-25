# Asymmetric Family64: support-only normalization stabilization

## Execution

GitHub Actions run `36085871325`, job `107917523045`, completed successfully on the self-hosted L4. Executed commit: `0fb1a1cc6d0be76376508f2c22520f48c7b34d6c`. Implementation: `src/rico/experiments/asymmetric_family64_stable.py`. Workflow: `.github/workflows/asymmetric-family64-stable.yml`.

This report transcribes the completed `STABLE_FOLD`, `OOF_ARM`, `STABLE_SUMMARY`, and `STABLE_VERIFIED` log entries. The previous experiment, run `36084977206`, supplies hash-verified legacy checkpoints and scores. Nine legacy checkpoints were replayed; six stabilized models were newly trained. No legacy model needed redundant retraining.

## Isolated repair

For each source feature j in prior block b, the new denominator is:

$$s_j = \max\left(\operatorname{std}_{S}(X_j),\;0.01\sqrt{\frac{1}{d_b}\sum_{k\in b}\operatorname{var}_{S}(X_k)},\;10^{-6}\right).$$

Here S is the support partition for a fold, or all FIT for inference. A completely constant block uses denominator 1. Ordinary source means and standard deviations retain the legacy float32 computation; block RMS accumulation uses float64. There is no clipping or gene-specific exception. The one-percent **standard-deviation** floor was fixed before training, with no tuning sweep. It corresponds to a variance floor of 0.0001 times the block mean variance. Neither TUNE nor HOLD prior statistics set these denominators.

The repair is opt-in on the experiment branch; production defaults and accepted artifacts were not overwritten. It is applied consistently to full-FIT inference and fold-training Family64 construction. Grouped ridge, its penalties, final Family64 output normalization, the four priors, response geometry, predicted-control gene shift, asymmetric input contract, and donor-KL objective are unchanged.

The architecture remains a single shared HopfieldEncoder(192,384,128), with query `[0;0;Family64]` and donor key `[0;observed Response64;Family64]`. The five folds, three initialization seeds, 90 updates, and original TUNE inference search are unchanged. The matched no-crossfit control still excludes each query fold from its donor bank but uses the full-FIT Family64 mapping. The cross-fit arm refits that mapping on the support folds and uses it for both queries and support keys.

## Numerical pathology resolved

For HMGB1 in fold 4, GRN source column 68 had support standard deviation `1.0454218681843486e-06`. Its repaired denominator is `2.745034908002708e-05`. The standardized query coordinate falls from approximately `143487.234375` to `5464.58203125`. This is still a large standardized input: the repair is a variance floor, not an input magnitude bound.

After ridge refitting and unchanged output normalization, HMGB1's maximum absolute Family64 coordinate falls from `1872.7166748046875` to `3.3200693130493164`. The maximum across all query coordinates in that fold falls to `14.026215553283691`. Thus the observed downstream descriptor explosion is removed; the result does not claim that every possible future prior outlier is bounded.

Among nonzero-variance source columns, the floor affects only one GRN coordinate in fold 4 in this five-fold diagnostic. Zero-variance gene-family and CORUM columns also receive the floor but have no varying training signal. The maximum query-coordinate magnitudes in folds 0–3 remain exactly the previously logged values: 15.201363, 12.175265, 12.812975, and 12.785928.

## TUNE comparison

All reported values are TUNE Pearson-delta, not HOLD. Canonical means seed 123457. Means average three separately scored models, not an ensemble.

| Model | Canonical TUNE | Three-seed mean |
|---|---:|---:|
| Original asymmetric recipe, replayed | 0.33413437008857727 | 0.33368146419525146 |
| Fold-bank control, legacy scaling | 0.3339219391345978 | 0.33349740505218506 |
| Cross-fitted Family64, legacy scaling | 0.33544430136680603 | 0.3349369168281555 |
| Fold-bank control, stabilized scaling | 0.3339219391345978 | 0.33349740505218506 |
| Cross-fitted Family64, stabilized scaling | 0.33548787236213684 | 0.3349473277727763 |

The three stabilized cross-fit scores are 0.33548787236213684, 0.33532676100730896, and 0.33402734994888306. Selected epochs remain 90,60,90, each with fixed temperature 0.040 and top-k 400,400,600 respectively. The repair's selected-score mean change is approximately +0.0000104: essentially unchanged. Two seeds slightly decrease. This is numerical hardening, not an established accuracy improvement.

All three rebuilt fold-bank controls retain their original selected and final tensor hashes, scores and policies. Cross-fitting after stabilization improves the mean by approximately +0.001450 over that matched control and +0.001266 over the historical asymmetric recipe. Improvement over the matched control is positive in all three seeds.

Conditional paired-bootstrap 95% intervals, after averaging per-perturbation scores across the three fixed seeds, are [-0.00002910,+0.00005165] for stabilized minus legacy cross-fitting and [-0.00176226,+0.00456057] for stabilized cross-fitting minus its matched control. Both include zero. These are descriptive, not adjusted for TUNE selection or evidence of independent generalization. Per-vector float64 differences and differences of stored float32 aggregate means differ by a few 1e-8 due to reduction order.

Under the original canonical inference policy imposed on already-selected checkpoints, the stabilized cross-fit gain is +0.00050753 over its matched control. As before, some selected-score improvement accompanies inference-policy changes. Two checkpoints select the final tested epoch; convergence was not established.

## Verification and limits

Synthetic tests verify support-only statistics, unchanged transformations of ordinary columns, and finite handling of constant columns. For each actual fold, adding 10000 to every excluded response-target64 row leaves the fitted Family64 predictions and scaled descriptors exactly unchanged. A full-FIT positive control verifies that labels can affect a fit that actually consumes them.

The independent verification process checked 13 input hashes and 38 output hashes, rebuilt six regressions (five folds and full FIT), checked saved normalization statistics, and replayed all 15 legacy/new checkpoints. Per-perturbation score vectors matched within 1e-7.

The response coordinate system remains frozen from full FIT, so this is still partial Family64 cross-fitting, not complete upstream fold independence. The shift/control predictors remain frozen. No HOLD response array was decoded, no HOLD score was computed, and no candidate was promoted.

Interpretation: the previous cross-fitting TUNE gain survives removal of the identified descriptor explosion. That argues against the gain depending on this particular pathology. It does not prove that the stabilized candidate improves HOLD.

## Saved outputs

Branch: `paper/asymmetric-family64-oof`.

Runner directory: `/home/machina/rico-controlstate-stopping-experiment/asymmetric_family64_stable/36085871325`.

Actions artifact: `10843324786`, named `asymmetric-family64-stable-36085871325`, 42 files, 15349021 ZIP bytes. SHA256: `65b2437b80e2f73158efb55403bb4826490f46fbfd7437329894d71d1496b124`.

Summary SHA256: `f44ba10b14b002c6d02bb67b0a76257132b466f8799cfd933d34c1e621736e2f`.

The artifact includes the fixed plan, support-derived normalizer parameters, full-FIT and fold Family64 tensors, new selected/final checkpoints, TUNE score vectors and searches, old-checkpoint replay records, diagnostics, and verification receipt. Legacy artifacts remain in run `36084977206` and are linked by hashes in the new receipt.
