# MIL Family64 transfer into Hopfield

## Hypothesis and comparison

The current MIL annotation representation may provide more useful query identity geometry to the selected asymmetric Hopfield encoder. Its sources are 676 HGNC groups, 5,628 GO terms, and 453 UniProt keywords. FIT-only ridge maps these 6,757 columns to 64 response coordinates, followed by FIT output standardization. Main Family64 has no CORUM, hash buckets, superclass flags, or membership cap.

The experiment uses the frozen expanded Hopfield split and seed 123457. The baseline is the independently source-pinned September 27 checkpoint, reproduced exactly by the preceding native Viper component gate.

Two arms are specified before inspecting outcomes:
- mil_exact: the literal MIL Family64 values (FIT standard deviation 1).
- mil_hopfield_scale: the same values multiplied by 1.4, matching the existing Hopfield family input scale.

The primary transfer question concerns the literal shared representation; the second arm diagnoses the existing consumer's input scaling. These arms transfer both MIL's annotation content and its fitted supervised coordinate construction. They do not isolate those two factors.

## Tensor path

A portable Family64 artifact contains a [2057,64] matrix, canonical HGNC row identifiers, the supervised FIT membership, and source hashes. Hopfield symbols resolve through the same GeneCatalog/GeneIdentity records.

The transfer requires exact identity-set equality between its 1703 supervised FIT genes and Hopfield FIT. The resulting matrices are [1703,64] FIT, [82,64] TUNE, and [272,64] HOLD.

Queries become [zero64, zero64, scale * Family64], with shape [n,192]. Donors retain [zero64, decoded-response-key64, zero64]. Both pass through the existing shared 192→384→384→128 encoder. The response bank, control shifts, donor teacher, and readout search remain fixed. Gradient-norm loss calibration follows the existing FIT-only recipe and is recomputed for the replacement input.

## Implementation review

Reviewed the export, alignment, plan wiring, and experiment entry point:
- Export authenticates the MIL dependency against its manifest and requires modern FIT-only source metadata.
- MIL teacher/student/proxy family arrays must be exactly equal.
- The first native launch caught a hash-convention mismatch before training: the MIL receipt hashes canonical sorted JSON, while the annotation artifact hashes file bytes. Both checks now use their corresponding representations; the catalogs are semantically identical.
- Identity alignment handles canonical symbols and validated aliases; uniqueness and supervised split equality are required.
- Only family_fit/family_tune/family_hold are replaced.
- Loss calibration, training, donor memory, and query encoding consume the replaced artifacts.
- Default Hopfield plans retain their original behavior.
- Three focused tests verify row ordering/scaling, rejection of supervised split leakage, and rejection of overlapping queries. All passed.
- Native Viper workers enforce declared files and source identity.
- HOLD truth is opened only after native training and TUNE policy selection complete. HOLD scoring in this experiment is an analysis receipt, not an independent Viper benchmark confirmation.

## Reproduction

Run tools/validation/run_hopfield_mil_family.py from the repository root with the prepared frozen input artifacts and deterministic CUDA environment. It writes native Viper run receipts and archive/reports/hopfield_mil_family64/results.json. No frozen model pointer is promoted by this experiment.

## Results (seed 123457)

| Input | TUNE Pearson delta | HOLD Pearson delta | HOLD change |
|---|---:|---:|---:|
| Frozen Hopfield baseline | 0.643241166 | 0.595914155 | 0 |
| Exact MIL Family64 | 0.638958123 | 0.594717739 | -0.001196415 |
| MIL Family64 × 1.4 | 0.638557176 | 0.594512902 | -0.001401253 |

Both transferred arms selected epoch 30, top-k 1600, fixed temperature 0.055.
The baseline selected epoch 60 with the same readout settings.
Selection used TUNE throughout. All scores above use the canonical float64
reporting metric; the training recipe retains its historical float32 selector.

The exact shared MIL representation is close to the baseline in this seed.
Matching the existing input scale did not recover the gap. This experiment
establishes a functional shared Family64 interface and identifies a small
performance cost for this direct transfer. Repeated matched seeds would be
needed to estimate the reliability of that difference.

Both arms executed through native Viper workers at source fc45f0a7.
Their native run paths, model file hashes, aligned identities, and full scores
are recorded in archive/reports/hopfield_mil_family64/results.json. A recursive tensor
comparison confirmed that every non-family field in the FIT and query artifacts
was exactly preserved (isolation_review.json).

## File hash convention

Artifact SHA-256 fields identify the exact stored file bytes. Canonical JSON
formatting, when used for a new artifact, precedes the write and file hash.
The final portable representation names these fields catalog_file_sha256,
dependency_file_sha256, and annotations_file_sha256. Tensor-content hashes are
separately labeled. New artifacts carry no legacy fields or embedded historical
receipts. The original receipt remains in its source artifact, authenticated by
dependency_file_sha256. Historical hash validation is confined to the input adapter.

This schema cleanup followed the frozen runs. The export and transfer adapters
were replayed against the actual input artifacts: all file hashes matched exact
bytes, and all transferred family tensors remained exactly equal to those used
in the experiment (hash_review.json).

## Verified baseline construction

The frozen Hopfield Family64 predates the modern MIL annotation representation.
At pinned source 13bd59cdade0978dff9105ce6a91c83d14e69e45,
research/response_objective/paper_split_inputs.py calls crossfit.raw_sources and
strength_confirmation.fitted_features. The raw source blocks are gene_family,
ppi_spectral, grn_ppr_src (ppi_joung_src.npz), and corum.

The gene-family builder at that revision (priors/family64.py) includes HGNC
groups, GO, UniProt keywords, heuristic superclass indicators, 2,048 identity
hash buckets, and a default cap of 128 active non-superclass features per gene.
The local pinned-source gene-family input has shape [2057,8810].
Hopfield fitting uses its FIT response coefficient frame, grouped ridge with
PPI penalty multiplier 0.125 and other multipliers 1.0, then FIT output
standardization and multiplication by 1.4.

The replacement arms use the actual modern MIL matrix: 6,757 complete biological
annotation columns, the MIL FIT response target frame, and its fitted ridge.
The modern main Family64 design contains no separate PPI, GRN, or CORUM blocks.
Consequently this experiment changes source composition, annotation encoding,
and the supervised target frame together. Its score difference cannot identify
the effect of CORUM alone. Both replacement arms use modern MIL annotations.
