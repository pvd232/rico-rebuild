# Reliability-ranked FIT exclusion

Question: does the weakest additional training cohort reduce out-of-sample accuracy, or does its breadth contribute useful signal despite weak individual phenotypes?

## Fixed design

Use the three verified outer-FIT folds (568, 568, 567 outer queries) with the same 82 inner-FIT queries per fold. The historical learned-G control, including the locked-zero process branch, is held fixed in architecture and loss. Seeds 123464, 123465 and 123466; select by inner Pearson-Δ with the original min-8, patience-5, max-32 stopping regime. Outer queries and targets stay identical across arms. Original TUNE and HOLD remain sealed.

Compare the all-development historical controls with three freshly trained arms:

- Published: retain only published membership within the development fold.
- Top half: retain all published development members plus the upper half of additional members ranked by within-perturbation split-half Pearson correlation.
- Random half: identical count; choose the additional members by fixed outcome-independent hash order.

Split-half reliability comes from exact native diagnostic 01MANASZY2W4QSMGM0FS8Z2FZ3 (report SHA-256 e7ca83ef126e25f694f4b2e9033bdf381b3845a1970f3002a1290514edaf2231). Only each development fold's additional members and their reliability values are exported to its selection receipt. Neither inner nor outer reliability/score is used to choose membership. The split-half statistic is per perturbation, computed independently from its measured cells.

For every arm, refit the response basis, cell projection, reliability, annotation normalization, teacher, identity and predictor using only retained FIT observations. Excluded genes are still prior-only graph context; their measured responses, donor keys and cells are absent. The control atlas and perturbation-local OT residual targets remain fixed. Do not compare a fit using inherited response geometry to these fresh fits.

| Fold | Full FIT | Published | Top/random half | Inner | Outer |
|---:|---:|---:|---:|---:|---:|
| 0 | 1053 | 443 | 748 | 82 | 568 |
| 1 | 1053 | 456 | 755 | 82 | 568 |
| 2 | 1054 | 461 | 758 | 82 | 567 |

Evaluate paired inner/outer scores, outer published and additional cohort means, paired per-query changes averaged across seeds and perturbation-bootstrap intervals. Compare top half against random half to distinguish reliability selection from donor count. The fold score is a diagnostic on the original FIT distribution, not the original HOLD benchmark; no production selection based on original HOLD.

Native stages validate the full original development identity hash, retained subsequence, context-only excluded suffix, inner and outer query identities, exact frozen outer truth, selected model manifest and data scope. Preserve exact receipts, run IDs, source snapshot, compact evidence and visual diagnostic. Reuse historical controls only for the identical folds and unchanged training code defaults; deliberate data-dependent bases and random streams cannot be identical to a different-size training set.

Selection receipt SHA-256 (fold-specific, no outer outcomes):
- fold0: f90b7992f914902559b873a55d8c929458c39dfe083141f1715b4f4003dc86b5
- fold1: 99fddd06a87c8318b73af382f3f5c6ac1685771d157b08fca2232659c200f3c6
- fold2: 09a01d48535205fecc20b1224fd5cf97a945903b47fc9a2d12a19a4dfc9b9b52

## Results

All 27 treatments verified locally before publication. All 27 exact selected-model, report and training payloads were independently preserved and verified in the private VIPER GCS workspace; no checkpoint was sent to the Mac. Each matched comparison rechecked original architecture, fresh fits, inner-selection policy, ordered outer truth, cohort counts and scope.

| Training set | Inner FIT | Outer FIT | Published outer | Additional outer |
|---|---:|---:|---:|---:|
| Full | 0.372325 | 0.366933 | 0.606245 | 0.186092 |
| Published only | 0.351954 | 0.352030 | 0.598653 | 0.165664 |
| Random half | 0.366379 | 0.361841 | 0.604138 | 0.178744 |
| Top half | 0.364843 | 0.362559 | 0.606429 | 0.178274 |

| Contrast | Paired outer-FIT delta | 95% interval |
|---|---:|---:|
| published minus full | -0.014904 | [-0.017183, -0.012684] |
| top half minus full | -0.004374 | [-0.005726, -0.003036] |
| random half minus full | -0.005092 | [-0.006588, -0.003618] |
| top half minus random half | +0.000718 | [-0.000823, +0.002255] |

Retaining the full development population performs best. Excluding the additional cohort reduces both groups' accuracy; retaining half recovers much of the lost accuracy. Top-ranked selection versus matched random selection differs by only +0.000718 with an interval crossing zero. This does not establish a reliability-selection benefit independent of training breadth. Retain all FIT members for production; no original TUNE or HOLD used. The absolute pseudo-HOLD scores are specific to these FIT folds and must not be compared directly with the original HOLD leaderboard.

Native aggregate 01MANZ9E7VCAQ8EFJXP0JSFKKN, report SHA-256 d6159ee20e0eed65cd011bbc18aada7de89f838b98eb9dc647bf1be6dd7ce5d2. [Vector diagnostic](evidence/retention.pdf), [matched scores and exact output receipts](evidence/summary.json). First aggregate attempt 01MANZ5SZYSWP6PZK992XS32RX rejected its startup environment because importing the training module configured CUDA in the NumPy process. Isolated imports corrected the mismatch; every scientific input and comparison stayed unchanged. Verified retry source e919b5fdbecea22dd14bdf984e795af0171ee261.

Focused regression checks: 15 passed, one skipped; typed fixture 3 passed, touched-source Ruff/Pyrefly clean. Repository-wide pre-existing active findings: 215 Ruff and 356 Pyrefly; archived 645 Ruff and 664 Pyrefly. Full raw diagnostics are retained privately.

## Final provenance and cleanup

All 27 original native terminal snapshots were published and independently resolved from remote storage with foreign-local access disabled. For each run the original report and training-record bytes were rehashed and matched their native references; the selected-model identity and size matched without transferring model bytes to the Mac or CPU. All original native payloads independently passed private VIPER publication checks. [Fold 0](evidence/fold0-native-closure.json), [Fold 1](evidence/fold1-native-closure.json), [Fold 2](evidence/fold2-native-closure.json).

Private compact recovery snapshot revision `df1f6988143b46ef3c91242ca07da3b03f6bcb133905f47f757adf103eb7c39a` (215 members, 18876682 bytes, every member independently rehashed). Portable native aggregate export manifest SHA-256 `0feaed63baae6d48d8c96aef8af7038986814012c7dab4386f55b9b0d0a84a51`; tar SHA-256 `7b4bc82ea28f8e820b80293a6cd6161f8ce9ac57f71a316132e51fc829cbccd8`. Final closure and resource-cleanup proof snapshot revision `c112a1d9b4bbdda82785045438d495b9c5016d059400cb23e41d918f168d528c` (28 members, every member independently rehashed).

All three task-owned Spot L4 instances, boot disks, and managed temporary NAT routers were independently confirmed absent through provider identity checks. The user’s pre-existing development CPU remains running. No original TUNE/HOLD access, additional training, checkpoint transfer to the Mac, or unrelated infrastructure change.
