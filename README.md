# Current MIL release

MIL model source: [src/rico/domain/shared_program/](src/rico/domain/shared_program/README.md).
[Viper stages](src/rico/stages/shared_program) and [plan](src/rico/plans/shared_program.py).

Start with [Viper model pipelines](docs/VIPER_MODEL_PIPELINES.md) and [MIL_CODE_MAP.md](docs/MIL_CODE_MAP.md) for the current model, Viper boundaries, and run command.
The selected annotation-only main Family64 model achieved **HOLD Pearson Δ 0.6230215662**
(seed 123464; development HOLD). See [the experiment decision](archive/FAMILY_EXPERIMENT_DECISION.md)
and [methods](docs/FAMILY64_NO_CORUM_METHODS.md). Superseded MIL implementations live in local
`archive/` directories; [ARCHIVE_MAP.json](archive/migrations/ARCHIVE_MAP.json) records the moves.

Fresh GPU/Viper confirmation: **verified**, with exact TUNE/HOLD array replay.
[Verification receipt](archive/reports/family64_no_corum_publication/verification.json).

---

## Frozen asymmetric Hopfield — MIL Family64, October 4

Expanded split: **TUNE Pearson delta 0.6388242347 / HOLD 0.5969482481**.
Seed 123457; modern annotation-only MIL Family64; training temperature 0.075.
TUNE selects the checkpoint; HOLD ranked hyperparameters during development.

Native Viper benchmark: **verified**, with exact checkpoint and prediction
artifact parity. The candidate artifact graph is published to Viper Cloud.

[Release and reproduction details](docs/FROZEN_MODEL.md) ·
[Active model pointer](models/asymmetric_hopfield.json) ·
[Publication receipt](archive/reports/hopfield_mil_family64_benchmark/publication.json).

Historical releases: [September 27 Hopfield split presets](archive/FROZEN_MODEL_20260927.md);
[September 25 Hopfield](archive/FROZEN_MODEL_20260925.md);
[September 29 Direct-MIL](archive/FROZEN_DIRECT_MIL.md).

# RICO

RICO rebuilds MANTRA inputs and models as explicit VIPER stages.

The first executable plan is
`rico.plans.atlas_foundation.declare_atlas_experiment()`. It:

1. downloads the pinned 10.6 GB K562 GWPS H5AD from Figshare with a
   plan-pinned `aria2c` binary;
2. selects one ordered cell set with symmetric five-MAD bounds for log total
   counts, log detected genes, and top-20 count fraction;
3. writes a slim H5AD whose expression matrix is CP10K-normalized, transformed
   with `log1p`, and stripped of legacy layers and derived annotations.

The published MIL inputs retain all supplied treated cells for the included
perturbations and the frozen 10,576-cell control reference. The inherited
`qc_pass_minimal` flag is true throughout the supplied atlas. The current
three-metric QC builder describes the effective frozen control-QC criteria.
Existing QC records remain readable; their historical mitochondrial-ceiling
metadata is accepted only for compatibility. The historical truth-audit tools
retain the original criteria for provenance replay.

The source is Figshare file `35773219` from the
[Replogle et al. processed Perturb-seq datasets](https://plus.figshare.com/articles/dataset/_Mapping_information-rich_genotype-phenotype_landscapes_with_genome-scale_Perturb-seq_Replogle_et_al_2022_processed_Perturb-seq_datasets/20029387).
VIPER verifies its expected byte count and SHA-256 before either build stage
runs.

The next executable plan is
`rico.plans.gene_panels.declare_gene_panel_experiment()`. It:

1. downloads the official GEARS `replogle_k562_essential` archive from Harvard
   Dataverse file `7458695` and verifies its 669,703,049 bytes and SHA-256;
2. rebuilds the 2,000-gene control-program panel by fitting Seurat v3 to the
   selected non-targeting cells after excluding mitochondrial, ribosomal,
   globin, MALAT1, and the frozen core immediate-early genes;
3. preserves the official GEARS 5,000-gene response axis in its exact order,
   joins it to the raw Figshare atlas by Ensembl ID, and retains response-axis
   immediate-early genes.

The response panel membership and order belong to the
[official GEARS K562 benchmark](https://dataverse.harvard.edu/api/access/datafile/7458695).
Both panel records are distinct outputs of one VIPER build stage.

Production H5AD reads use the shared `rico.data.fast_h5ad.FastH5ADLoader`. It
preserves requested row and gene order, reports missing genes explicitly, and
uses the retained MANTRA column-first path for dense cell selections.

Current prior preparation is described in [MIL_CODE_MAP.md](docs/MIL_CODE_MAP.md)
and [Family64 methods](docs/FAMILY64_NO_CORUM_METHODS.md). Historical experiment
methods, reviews, and release notes are preserved under [archive/](archive).
[ARCHIVE_MAP.json](archive/migrations/ARCHIVE_MAP.json) records their original and current paths.
[STAGE_LAYOUT.json](STAGE_LAYOUT.json) and
[PRIORS_DOMAIN_LAYOUT.json](archive/migrations/PRIORS_DOMAIN_LAYOUT.json) record active code ownership.

Run the focused workspace tests:

    python -m pytest -q

Build a plan with
`viper.authoring.plan()`. Pass that plan directly to `viper.execution.run()`.

Benchmark specifications belong under `benchmarks/`.

[Repository layout](docs/REPOSITORY_LAYOUT.md) describes where configuration,
inputs, Viper runs, historical records, and presentation files belong.
