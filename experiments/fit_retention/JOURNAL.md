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
