# Modern annotation Family64: accepted fallback and causal controls

## Decision boundary

The graph-only replacement did not reach the historical CORUM-subtracted-student baseline (development HOLD Pearson delta 0.621092629). The compliant fallback uses complete, canonical HGNC/GO/UniProt memberships in every Family64 consumer. Removing CORUM from both the direct student descriptor and canonical proxy descriptor reaches 0.622903452 HOLD, with TUNE 0.664264041. This is single-seed development evidence; repeated HOLD inspection means it is not an untouched final test. Native Viper verification and publication are reported separately.

No Family64 residual bypass or distillation was introduced. The fallback retains the existing supervised 64-dimensional representation, rebuilt from biological annotations. It does not claim successful removal of Family64.

## Frozen source records and identity joins

| Object | Shape / contents | Construction |
|---|---|---|
| GeneCatalog | 2,057 GeneIdentity records | Existing validated HGNC identifiers; all feature and split rows join by HGNC ID |
| Modern incidence A | 2,057 × 6,757 | Binary, deduplicated memberships from frozen source records |
| HGNC columns | 676 | Explicit HGNC group IDs |
| GO columns | 5,628 | All frozen terms: 1,279 MF, 3,372 BP, 977 CC |
| UniProt keywords | 453 | Pinned retained keyword vocabulary |
| CORUM block C | 2,057 × 128 | Authenticated original CORUM source block |
| FIT/TUNE/HOLD | 1,703 / 82 / 272 genes | Unchanged canonical split membership |
| Response output | 5,000 genes per query | Unchanged response basis, targets and scoring axes |

Modern incidence has no disambiguation hashes, heuristic superclass flags, per-gene membership cap, or duplicated GO257 block. Source selection is frozen; “modern” describes the canonical complete annotation representation, not a newly downloaded release.

The historical gene-family block had 8,810 columns, including 2,048 hash buckets and nine superclass flags. Rebuilding its frozen records reproduces the historical raw matrix exactly. The 128-membership cap removed three memberships from one FIT gene. Original main Family64 selected gene_family + CORUM + GO257; the raw source archive also contains PPI/GRN blocks, but those were not selected for main Family64. The separate control branch does use PPI/GRN.

## FIT-only supervised coordinates

For main Family64, concatenate X = [A, C], shape 2,057 × 6,885. Standardize each column using FIT statistics, with the original 1% source-block RMS floor on standard deviations. Let S be its 1,703 FIT rows after centering, and Y be the unchanged 1,703 × 64 whitened, observed-response-derived targets. Set Λ = 100,000 I. Solve in float64:

\[
B=\Lambda^{-1}S^T(I+S\Lambda^{-1}S^T)^{-1}(Y-\bar Y).
\]

The equivalent objective is ||SB − (Y − mean(Y))||²_F + tr(BᵀΛB). Neither TUNE nor HOLD responses enter this solve. All-gene predictions are centered and scaled by FIT prediction statistics to obtain F ∈ R^(2057×64).

Partition B by input source. Center each source contribution on FIT and divide by the **same full prediction scale**. Contributions sum to F. The direct student descriptor is F_student = F − F_CORUM; teacher inputs retain F. In the accepted fallback the canonical proxy descriptor is also F_student. CORUM memberships in the existing process graph are retained; this experiment removes its separate ridge contribution from student/proxy descriptors.

## Where the input enters

```mermaid
flowchart TD
    A["Canonical annotations: 2057 × 6757"] --> R["FIT supervised ridge: 64 outputs"]
    C["CORUM: 2057 × 128"] --> R
    R --> T["Teacher: full modern Family64"]
    R --> S["Subtract CORUM contribution: 2057 × 64"]
    S --> Q["Student identity: Family64 + Interaction112 = 176"]
    S --> P["Canonical cosine proxies: top 16 FIT donors"]
    P --> H["Existing heterogeneous response graph"]
    Q --> M["Existing query and retrieval model"]
    H --> M
```

The student’s identity width stays 176. FIT-only standardization and row normalization of the chosen proxy descriptor produce cosine similarities to 1,703 FIT donors. Each query excludes its own observed response; 16 retained neighbors receive softmax weights at temperature 0.18. Both compiled graph seeds and dynamically masked episode construction use the same descriptor. Region/regulatory/process topology and observed donor response values remain unchanged.

The control Family64 branch uses [A, PPI128, GRN256, CORUM128], shape 2,057 × 7,269. Its ridge targets are the original FIT control targets. Relative penalties are 1 for modern/GRN/CORUM and 0.125 for PPI. Output coordinates retain the original 1.4 multiplier. Refit the existing 64→256→256→64 control-distribution MLP on FIT, selecting its epoch by TUNE KL. Its 64 probabilities decode to 20 control coordinates; the existing FIT-only ridge maps those to the 5,000-gene control shift. Teacher identity is modern Family64 + Interaction112 + standardized Control64, width 240. Old prepared Family64 identity bytes are ignored; a NaN-poison gate verifies that they cannot affect student predictions.

## Annotation-content ablations

To avoid confounding architecture with annotation cleanup, keep teacher/control/proxy state, Interaction112, student noise scale, splits and model architecture fixed. Replace only the direct student's refitted descriptor. Each comparison uses the same float64 solver and CORUM contribution subtraction.

| Arm | Single change relative to the refit control |
|---|---|
| Legacy refit | Same historical features; measures numerical-refit effects |
| No hash | Delete hash columns; do not refill the old membership cap |
| No superclass | Delete the nine heuristic columns |
| Uncapped | Restore memberships using the identical frozen vocabulary; retain hashes/flags |
| Modern, GO257 retained | Replace historical gene-family content with complete canonical memberships |
| Modern, GO257 removed | As above, additionally remove the duplicate GO block |

The modern full-system fallback is a separate experiment: it rebuilds every Family64 consumer, including controls and proxies. Legacy feature controls are diagnostic only and cannot become the final fallback.

## Training and review

Seed 123464, fresh teacher and student, original 25 initial teacher epochs, one teacher epoch per predictor pass, 32-pass ceiling and unchanged TUNE plateau selection. All data and graph structures are GPU resident. Query batches of 128 and response packs of 64 preserve the existing objective and fit within the measured L4 memory budget. These are not dataset subsampling.

Code-backed review gates cover canonical identities and source hashes, exact historical raw-feature reconstruction, FIT-only fitting, bounded legacy numerical replay, source-contribution reconstruction, exact unchanged upstream dependency tensors, canonical proxy seeds, teacher input/trajectory equality for student-only controls, finite gradients for the unchanged model, and strict checkpoint replay. The accepted modern input additionally passes old-identity poisoning and CORUM proxy boundary tests. Final Viper reruns use declared inputs and compare full TUNE/HOLD prediction arrays exactly to the sprint checkpoint. Artifact archives deduplicate content and verify each cloud file before recording success.

Implementation: `src/rico/priors/modern_annotations.py`, `src/rico/priors/supervised_family.py`, `src/rico/domain/shared_program/inputs.py`, `tools/prepare_modern_family.py`, `tools/prepare_annotation_covariates.py`, `tools/run_annotation_covariates.py`, `tools/finalize_modern_family.py` and `tools/archive_family_experiments.py`.
