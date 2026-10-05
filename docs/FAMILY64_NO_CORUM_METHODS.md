# Annotation-only main Family64

This document describes the October 4 result. See [the current models](ORIGINAL_SOURCE_MODELS.md) for the original-source reconstruction and confirmed scores.

The main annotation matrix A has shape 2,057 × 6,757: 676 HGNC groups,
1,279 GO molecular-function terms, 3,372 GO biological-process terms,
977 GO cellular-component terms, and 453 UniProt keywords.
GeneCatalog/GeneIdentity HGNC identifiers define row joins.
Memberships and source checksums are frozen.

The FIT subset contains 1,703 rows. Columns use FIT centering and scaling,
with the existing 1% source-block RMS standard-deviation floor and absolute
floor of 1e-6. Y contains the fixed 1,703 × 64 FIT response targets.

    B = argmin ||A_fit_standardized B - (Y - mean_fit(Y))||_F²
               + 100000 ||B||_F².

B has shape 6,757 × 64. The float64 solver uses the equivalent dual system.
All-gene predictions use FIT prediction moments for output centering and
scaling. F has shape 2,057 × 64 and enters teacher, student, and canonical
proxy inputs directly. Main Family64 has zero CORUM source columns.

The student concatenates F and the fixed Interaction112 block, giving 176
coordinates. Teacher conditioning adds frozen Control64, giving 240
coordinates. Canonical proxies use FIT-standardized, row-normalized F,
cosine similarity, 16 eligible donors, and temperature 0.18.

The complete control branch retains its prior modern-baseline values:
control Family64, predictor weights, standardized probabilities, selected
epoch, and 5,000-gene shifts. Its fitting design contains annotation6757 +
PPI128 + GRN256 + CORUM128. Existing CORUM process evidence remains active.
Response targets, cell pool, basis, Interaction112, graph topology, and
evaluation populations remain fixed.

Seed 123464 uses the exact prior recipe, including 25 initial teacher epochs,
alternating teacher/predictor training, TUNE selection, and plateau stopping.
Pass 6 was selected after 8 passes; sprint scores were available in 210.15 s.

| Pearson Δ | Previous modern baseline | Selected model | Difference |
|---|---:|---:|---:|
| TUNE | 0.6642640412896686 | 0.6643030114567650 | +0.0000389701670963 |
| HOLD | 0.6229034516497635 | 0.6230215662130288 | +0.0001181145632654 |

These are same-seed development results. HOLD has informed model development;
multi-seed robustness is outside this comparison.

Implementation: [annotation preparation](../tools/prepare_family64_no_corum.py),
[supervised Family64](../src/rico/priors/supervised_family.py), and
[model inputs](../src/rico/domain/mil/inputs.py).
[Review](results/family64_no_corum_20261004/REVIEW.md) ·
[Release verification](../archive/reports/family64_no_corum_publication/verification.json).

The supplied treated population includes all cells for the selected
perturbations. The frozen control reference contains 10,576 cells under
the effective three-metric QC policy documented in PR #14.
