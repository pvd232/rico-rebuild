# Current release: annotation-only main Family64

The selected main Family64 design contains 6,757 annotation columns. All 64
coordinates and their normalization are fitted from those annotations and FIT
response targets. Teacher, student, and canonical proxies receive this same
descriptor. The complete control-state branch remains equal to the prior
modern baseline.

| Pearson Δ | Previous modern baseline | Selected main Family64 |
|---|---:|---:|
| TUNE | 0.6642640412896686 | 0.6643030114567650 |
| HOLD | 0.6229034516497635 | 0.6230215662130288 |

Seed 123464; identical recipe; pass 6 selected after 8 passes; 210.15 seconds to
sprint scores. HOLD remains development evidence. The observed improvement is
small and comes from one matched seed.

Code review and CUDA gates verify the annotation-only ridge width, all three
consumer paths, exact control/dependency preservation, canonical proxy
similarity, finite gradients, and strict checkpoint reload.
Methods: [main Family64](FAMILY64_NO_CORUM_METHODS.md).
Release verification: [receipt](archive/reports/family64_no_corum_publication/verification.json).

---

# Previous release: Family64 replacement decision

**Accepted fallback:** modern canonical annotations in every Family64 consumer, with CORUM removed from student and proxy descriptors. TUNE **0.664264041**, development HOLD **0.622903452** versus historical HOLD **0.621092629**.

Graph replacement failed the score criterion. The fallback retains supervised Family64 and existing Interaction112, without arbitrary hashes, heuristic superclass flags, membership truncation or a duplicate GO257 block. It uses the existing GeneCatalog/GeneIdentity classes. No new residual shortcut or distillation was added.

## The annotation covariate was tested

| Student-only intervention | TUNE | HOLD | HOLD change vs refit control |
|---|---:|---:|---:|
| legacy | 0.664603799 | 0.621092655 | +0.000000000 |
| no_hash | 0.664653220 | 0.622023419 | +0.000930764 |
| no_flags | 0.664541680 | 0.621065770 | -0.000026884 |
| uncapped | 0.664604133 | 0.621092734 | +0.000000079 |
| modern | 0.664491015 | 0.621984931 | +0.000892276 |
| modern_no_go | 0.665266557 | 0.621999905 | +0.000907250 |

Teacher, controls, canonical proxies, Interaction112, noise scale, architecture and recipe were held fixed. Complete common teacher trajectories matched exactly. The legacy control recovers the historical HOLD score within 3e-8. Removing hashes helped for this seed; superclass removal and restoring the three capped memberships were negligible; complete modern content remained competitive. Annotation cleanup alone does not explain the large graph-replacement regression. These controls do not identify which graph-learning, interaction-encoding or retrieval mechanism caused that regression.

## Full-system clean fallback

| Canonical proxy descriptor | TUNE | HOLD |
|---|---:|---:|
| Modern Family64, CORUM retained | 0.662535793 | 0.620925668 |
| Modern Family64, CORUM removed | 0.664264041 | 0.622903452 |

The accepted HOLD gain is 0.001810823; paired gene-bootstrap 95% interval [0.000270423, 0.003492324]. This interval is conditional on this seed and development set. HOLD was repeatedly inspected during development, so this is not independent final-test evidence.

Methods and diagrams: `MODERN_FAMILY_METHODS.md`. Explicit implementation review: `FINAL_FAMILY_REVIEW.md`. Promoted recipe: `configs/shared_program_modern_baseline.json`, using `inputs/modern_family_proxy_removed`. Native Viper verification: `archive/reports/final_modern_family/verification.json`. Verified preservation indices: `archive/reports/family_archive/*/publication.json`.

## Completed replacement experiments

| Experiment | TUNE | HOLD |
|---|---:|---:|
| flat_annotation_control_a0p01_20261004_s123464 | 0.640136227 | 0.593876726 |
| flat_annotation_direct_a0p1_20261004_s123464 | 0.649423960 | 0.595157329 |
| frozen_annotation_control_20261004_s123464 | 0.637656213 | 0.591901164 |
| frozen_annotation_direct_20261004_s123464 | 0.636808210 | 0.587950232 |
| gene_ridge_0p1_direct_20261004_s123464 | 0.646575285 | 0.596378362 |
| gene_ridge_1_direct_20261004_s123464 | 0.646679674 | 0.592218002 |
| gene_supervision_control_20261004_s123464 | 0.639466880 | 0.597214009 |
| gene_supervision_direct_20261004_s123464 | 0.635815964 | 0.589695765 |
