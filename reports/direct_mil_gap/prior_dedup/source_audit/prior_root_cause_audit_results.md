# PPI and GRN root-cause investigation

## Confirmed conclusions

This is a completed producer/data diagnostic, not another predictive-model experiment. The accepted GRN-PPR artifact already contains the diffusion collapse. The corrected cloud PPI producer can be reproduced exactly. The 892 target-edge differences are fully attributable to source-identifier resolution changing when the candidate gene universe expands. They are not unexplained missing APID data.

Completed Actions runs:

- `36104466830`, commit `20852551daabadd2d8561dd37e5c23f6718ae316`: original GRN producer replay and PPI compression audit. Artifact `10849944916`.
- `36104625194`, commit `abc90c1ff821d0bf1c46cb6a2b2dc8365d440a71`: all six raw interaction sources reparsed under both identifier universes; source-record and raw feature parity. Artifact `10849923651`.
- `36104716268`, commit `ab568dcae6036c08f653992c4deddb98041cee6b`: recorded PPI compression reproduced exactly at one BLAS thread. Artifact `10849958768`.

No accepted artifacts or model weights were modified. No benchmark HOLD response arrays were read. The previously verified original asymmetric model's canonical HOLD PD remains 0.5707383155822754; this audit supplies no new predictive score or evidence that a repair improves it.

## 1. The accepted GRN is already collapsed

The actual GRN producer is `01M38PBZAZKWN4AFJKSTCRA9BX`. Its resolved PPI pointer was fetched from Viper Cloud, checksum-verified, and matched to the recovered PPI-producing run. This is not an inference from a similarly named local file. The pinned implementation at `8b9024ebaac9efd3ce51e19309477787c673e02c`, its actual recorded inputs, and its recorded configuration reproduce all values of accepted `grn_ppr_src.npz` exactly: maximum absolute difference **0**. Its file SHA-256 is `7f10b8ee8fe04e11044db332812dacf81f27789ad6bb1076aa3b97cac9ecb65c`. This is the artifact used by the working baseline.

The source matrix has 36 nonzero regulatory-source rows and 3,005 nonzero directed entries. After the inherited spectral-PPI mixing and row-sum gate, the transition matrix contains just **one nonzero outgoing row, DMRTA2, and 47 entries**. The other **35 regulatory-source rows are erased**. DMRTA2's transition row sums to **0.5**, not 1.

In the uncompressed PPR result, **2,054 of 2,057 rows are exactly equal to alpha times the restart row**. The restart uses gene-family neighbors for regulatory orphans and the identity row otherwise. Thus this feature is overwhelmingly a compressed restart representation, not a functioning biological diffusion. The Frobenius norm of its difference from restart-only is approximately **0.003996 times** the norm of the full PPR output. This ratio is a norm ratio, not a variance-explained percentage.

The expanded artifact has the same pathology: one active outgoing row among 17,281 genes and 498 transition entries. The problem was not introduced solely by expansion.

### Mechanism

The stage constructs a purported PPI adjacency as `K = E @ E.T`, where `E` is a centered spectral embedding. Such a Gram matrix is not an ordinary nonnegative interaction adjacency. Because the embedding is centered, `E.T @ 1` is approximately zero, so `K @ 1` is approximately zero. Before the additional modality scalings, removing the diagonal makes the off-diagonal sum approximately `-||E_i||^2` for each nonzero row.

The implementation mixes these signed similarities with a row-normalized nonnegative regulatory matrix, removes the diagonal, then zeros every row with nonpositive total weight. This systematically deletes the outgoing graph structure; it is not a lack of source data. In the accepted 2,057-node input, 2,050 rows have negative off-diagonal Gram sum in a float64 diagnostic. The median diagonal is approximately 130.793, whereas complete Gram row sums range only from -0.146484 to +0.070313 in the recorded float32 construction.

There is a separate normalization defect: `clamp(row_sum, min=1)` does not normalize positive rows whose sum is below one. It leaves a single available modality at half mass after a 50/50 mixture. This explains the surviving row sum of 0.5.

A topology-only counterfactual replacing the Gram matrix with actual nonnegative binary PPI edges, without otherwise repairing that normalization, restores **2,016 active rows and 189,936 transition entries** on the same original universe. This is not a trained candidate and does not establish a HOLD benefit.

## 2. The corrected cloud PPI producer is reproducible

Every primitive interaction source was reparsed with the pinned original implementation and the original 2,057-gene catalog/request manifest. For every source, all saved source indices, raw-record IDs, endpoints, weights, and degree weights match the corrected cloud edge archive exactly. The source-specific adjacency blocks, presence columns, degree columns and localization columns reconstruct the entire **2,057 x 12,360 uncompressed feature matrix exactly**.

| Source | Raw rows | Accepted original-catalog records |
|---|---:|---:|
| BioGRID | 1,282,959 | 549,838 |
| IntAct | 1,173,271 | 225,540 |
| HuRI | 52,548 | 9,977 |
| APID | 1,136,836 | 459,429 |
| Complex Portal | 2,499 | 125 |
| ComPPI interactions | 1,196,906 | 257,973 |

Accepted records may have only one resolved endpoint and are not unique binary graph edges. Source byte identities were checked; no newer database release was substituted.

The original centered scikit-learn SVD also reproduces the corrected cloud **2,057 x 128** PPI embedding exactly when the numerical execution uses **one BLAS thread**. The first diagnostic ran with four threads and had RMSE 0.000246248 and relative Frobenius difference 0.0000853763. The one-thread replay reduced both to **zero**. The original Viper startup records one-thread OMP/MKL controls. There is no remaining unexplained original-universe PPI reconstruction discrepancy in these checks.

The earlier custom PyTorch SVD was an unnecessary implementation change, not the original producer. On the same unchanged matrix, it differs from the four-thread original-algorithm reconstruction by relative Frobenius norm 0.252946 before rotation alignment, **0.0907945 after optimal orthogonal alignment**, and **0.0332431 in the Gram matrix**. These are mismatches between approximations, not errors against an exact full-rank SVD. They show that the substitution changed more than column signs. The investigation does not assign a particular HOLD loss to that substitution.

## 3. All 892 graph-edge changes have source-level explanations

The corrected cached binary graph has 93,608 target-target edges; the expanded graph's target-induced block has 92,716. There are **892 removals and zero additions**. All 892 removed pairs were traced to **1,039 underlying source records**, and the expanded parser's cached endpoint/weight arrays replay exactly too.

The previous shorthand explanation that old aliases were simply removed was incomplete. **Zero original symbol-lookup keys changed their assigned row.** Adding new genes made earlier names in a source record newly resolvable, so the existing first-match parser stopped at a different gene before reaching its old fallback. Twelve previously singleton UniProt accession mappings also became ambiguous in the larger universe and were excluded by the expansion policy.

Among unique removed pairs, 870 have at least one record exhibiting an earlier newly resolved symbol match, and 82 have at least one other-resolution record, all from APID. Those sets overlap on 60 pairs; the disjoint accounting is 810 earlier-symbol-only, 22 other-only, and 60 both. Source attribution also overlaps: 801 removed pairs had IntAct support, 82 APID support, and 105 ComPPI support. These numbers must not be summed as disjoint groups.

Concrete source records:

- **IntAct row 28,289:** the record names **MBD4**, protein `O95243`, and also lists its alias `MED1`. With MBD4 absent from the restricted lookup, the old parser attached this interaction to the distinct target gene **MED1**, producing `CSNK2B—MED1`. The broader lookup instead resolves **MBD4**, producing `CSNK2B—MBD4`.
- **IntAct row 33,118:** the record names **NEDD4**, protein `P46934`, with alias `RPF1`. The restricted lookup produced `HGS—RPF1`; the expanded lookup produces `HGS—NEDD4`.
- **APID row 21,196:** the source explicitly names `H3F3B` and uses protein `P84243`. The old catalog did not resolve that name and fell back to **H3-3A** via its accession mapping. The expanded catalog resolves **H3-3B**. Histone and other shared-protein cases require explicit one-to-many handling; this audit does not assert that every resulting gene-level assignment is uniquely established.

This demonstrates a pre-existing **universe-dependent identifier-resolution defect**, not just random loss of edges in the new graph. Some old target edges clearly arose from aliases of genes outside the restricted catalog. Conversely, source-row traceability alone is not blanket biological certification of every new assignment.

## Required repairs and scope

Identifiers should be resolved against a versioned global canonical registry, with typed protein identifiers and explicit shared-accession/alias ambiguity handling, **before** restricting to a graph universe. This separates identity resolution from node selection. Source-update, mapping-repair, compression and node-expansion contrasts must remain separately identified.

PPI compression should use the recorded implementation/configuration and numerical controls for the reproduction arm, not a silently substituted solver.

The GRN random walk needs a nonnegative adjacency with its intended biological meaning, proper division by each positive row sum, and an explicit dangling-node policy. Actual PPI edges are the natural physical-network input; a rectified spectral-affinity graph would be a different modeling choice and must not be called the same physical PPI graph. Validate the adjacency before row gating so that deletion does not hide an invalid signed input. Assert row-sum and edge-retention invariants.

These are established repair targets. No repaired predictive model has been trained in this diagnostic, no improvement is promised, and the accepted baseline remains unchanged.
