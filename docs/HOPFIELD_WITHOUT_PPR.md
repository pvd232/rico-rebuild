# Hopfield Family64 with three prior sources

## Source design

The current Family64 producer accepts exactly gene_family (8,810 columns),
ppi_spectral (128 columns), and corum (128 columns). The raw design is
[2057,9066]. Source files and the canonical gene catalog have pinned SHA-256
hashes of their exact stored bytes in configs/hopfield_family_sources.json.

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
- The publication command supplies the three-source builder by default.
- Canonical HGNC identity joins reject duplicated or overlapping query rows.
- Only FIT response coefficients enter SVD and ridge fitting.
- Every downstream family consumer receives the newly fitted matrices.
- Fresh scaling and coefficients are persisted with the source widths and hashes.

Before removal, the extracted numerical implementation reproduced all frozen
Hopfield Family64 values exactly: maximum and RMS error both 0.0. This establishes
the unchanged fitting recipe before deleting the source block. The historical
comparison appears in reports/hopfield_without_ppr/builder_review.json.

## Execution

python -m rico.commands.publish_hopfield_benchmark --input-dir inputs/hopfield/expanded --family-prior-dir inputs/hopfield/family_priors --experiment-id hopfield_without_ppr_20261004_s123457 --candidate-only

TUNE selects the checkpoint and readout. HOLD is reported afterward through the
registered Viper evaluation stage. Original frozen receipts remain historical
records of the earlier construction.
