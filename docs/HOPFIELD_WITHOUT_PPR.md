> Historical experiment: commands and source paths below refer to the source revisions in its receipts. The three-source implementation is now archived.

# Hopfield Family64 with three prior sources

## Source design

The current Family64 producer accepts exactly gene_family (8,810 columns),
ppi_spectral (128 columns), and corum (128 columns). The raw design is
[2057,9066]. Source files and the canonical gene catalog have pinned SHA-256
hashes of their exact stored bytes in archive/configs/hopfield_family_sources.json.

The 256-column diffusion prior is absent from the source declaration and
regression design. Source scaling, ridge coefficients, and output scaling are
fitted afresh on the 1,703 FIT perturbations. The ridge has shape [9066,64].
Supervision retains the selected Hopfield FIT response-coefficient SVD64 frame.
Source penalties remain 100000 for gene_family/CORUM and 12500 for PPI spectral.
The fitted output retains the existing factor of 1.4.

The [1703,64], [82,64], and [272,64] FIT/TUNE/HOLD matrices enter the existing
asymmetric 192-dimensional query view. Donor response values, control shifts,
training hyperparameters, and the TUNE checkpoint/readout selection remain fixed.
The separate control predictor is preserved under the standing user instruction;
this intervention removes the diffusion source from the query Family64 producer.

## Implementation and review

- Numerical fitting lives in priors/hopfield_family.py.
- The declared fit_hopfield_family stage owns alignment, source-file validation,
  fitting artifacts, and the new FIT/query representations.
- The stage requires exactly three registered sources; extra sources fail.
- The training plan requires an explicit Family64 producer. Frozen Family64
  reuse requires an explicit historical replay flag.
- The publication command supplies this builder with --family-mode three-source.
  The adopted benchmark defaults to the modern MIL Family64 transfer.
- Canonical HGNC identity joins reject duplicated or overlapping query rows.
- Only FIT response coefficients enter SVD and ridge fitting.
- Every downstream family consumer receives the newly fitted matrices.
- Fresh scaling and coefficients are persisted with the source widths and hashes.

Before removal, the extracted numerical implementation reproduced all frozen
Hopfield Family64 values exactly: maximum and RMS error both 0.0. This establishes
the unchanged fitting recipe before deleting the source block. The historical
comparison appears in archive/reports/hopfield_without_ppr/builder_review.json.

## Execution

python -m rico.commands.publish_hopfield_benchmark --input-dir inputs/hopfield/expanded --family-mode three-source --family-prior-dir inputs/hopfield/family_priors --experiment-id hopfield_without_ppr_20261004_s123457 --candidate-only

TUNE selects the checkpoint and readout. HOLD is reported afterward through the
registered Viper evaluation stage. Original frozen receipts remain historical
records of the earlier construction.

## Initial matched result

Seed 123457, expanded preset, 180 updates:

| Construction | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|
| Historical four-source Family64 | 0.6432411656111365 | 0.5959141545978965 |
| Fresh three-source Family64 | 0.6399378045867016 | 0.5939161744752557 |

TUNE selected epoch 70, top-k 1600, fixed_055. The initial run retained the
historical ridge strength and output multiplier. Native Viper training and
registered HOLD evaluation succeeded; independent benchmark confirmation was
not requested. The file-byte hashes and exact run path are in
[results.json](../archive/reports/hopfield_without_ppr/results.json).

The artifact review compared every non-Family64 FIT/query field before and
after the new fitting stage. All were exactly unchanged, including control
shifts, response coefficients, decoder, donor values, policies, and identity
axes. Three focused plan tests passed.

## Predeclared local tuning

The hypothesis is that removing a source changes the appropriate ridge strength
or query input magnitude. The four candidates vary one factor from the matched
reference: ridge strengths 25000 and 400000 (reference 100000), or output
multipliers 1.0 and 2.0 (reference 1.4). The relative PPI penalty remains 0.125;
gene-family and CORUM retain relative penalty 1.0. Each candidate uses seed
123457 and the same 180-update schedule and TUNE readout search.

The training-only plans have no HOLD truth input or evaluation stage. Maximum
TUNE Pearson delta selects among these four candidates and the reference.
Selection is saved before the selected configuration receives registered HOLD
evaluation. The search is a small local sensitivity study with one seed.

Ridge strength and output multiplier belong to HopfieldFamilyConfig and enter
the declared fitting stage. They are stored in the fit record and transform,
so Viper configuration and artifact lineage identify the settings. The code
review checked the configuration path through command, plan, stage, and fitter,
FIT-only scaling/SVD/ridge, candidate selection, and unchanged control data.
