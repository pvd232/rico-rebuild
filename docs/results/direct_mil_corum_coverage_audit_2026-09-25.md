# CORUM coverage audit — 2026-09-25

The current CORUM input covers **214 of 2,057 genes (10.4%) because its builder retains only 128 selected complex-membership columns**. Replaying the pinned XML and accession mapping reproduced the current matrix and mask exactly. This is a verified coverage constraint; the audit does not establish whether the original ranking policy was intentional.

| Read-only finding | Count |
|---|---:|
| Complex nodes in the XML | 4,274 |
| Eligible complexes with 3–200 members in the target catalog | 555 |
| Retained complexes | 128 |
| Members per retained complex | 3 for every column |
| Distinct retained target-membership columns | 95 |
| Genes covered by retained columns | 214 |
| Genes covered by all eligible complexes | 974 |
| Additional genes available without truncation | 760 |

`src/rico/priors/interactions.py::build_corum` resolves protein accessions onto the target catalog, retains complexes with 3–200 resolved target members, sorts by **ascending membership count and then identifier**, and takes the first `output_dim=128`. In the inspected source, `CorumConfig` begins at line 77; `build_corum` at 495; eligibility, sorting, truncation, and mask construction are at 549–561. All 128 selected columns therefore come from the 197 eligible complexes with three target members. Thirty-three columns repeat another selected target-membership pattern. Distinct biological complexes may coincide after restricting their membership to this catalog.

The mask is exactly `any(E != 0, axis=1)`: membership in a selected complex. All **1,843 rows outside the mask are exactly zero**. There are no propagated or imputed CORUM values being discarded by the new masked fusion. The split coverage is **150 FIT / 33 TUNE / 31 HOLD**.

There is a normalization difference. Historical `direct_mil_1500_clean_recovery.py::build_clean_family64` consumes every `E` row without applying the mask, and `_clean_standardize` estimates CORUM means and scales from all 1,427 FIT rows. Zero rows consequently become a constant centered vector. The unified `raw_prior_mlp` estimates normalization from the 150 covered FIT rows and leaves uncovered rows zero with an explicit coverage mask. Its comparison against Family64 changes both the representation learner and the treatment of missing membership information.

A targeted future comparison could retain all 555 eligible membership columns, or the 425 distinct target-membership columns, before learning compression. The available source would then cover 974 genes (47.4%). This audit establishes source availability and exact reconstruction, **not a predicted Pearson Delta improvement**.

The current panel inputs and running models were unchanged. No model was trained and no benchmark treated-response array was read for this audit. Exact artifact identities and machine-readable findings are in `direct_mil_corum_coverage_audit_2026-09-25.json`.
