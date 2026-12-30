# RICO · G and Hopfield

**G is the default MIL prediction checkpoint.** It uses a 256-coordinate student,
corrected STRING112 features, the v2 heterograph and a reliability-weighted FIT
residual. The [release selection](experiments/mil_g_20261223/epoch12-selection.json)
fixes epoch 12. The split contains 1,703 FIT, 82 TUNE and 272 HOLD perturbations.

On a configured RTX PRO 6000 with the project environment and private storage access:

```sh
python -m rico.commands.model_pipeline fetch --reference
python -m rico.commands.model_pipeline smoke --model mil
python -m rico.commands.model_pipeline predict --split hold --output g_hold.npz
```

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|---:|
| MIL · G (default) | 123467 | 0.6726125513 | 0.6347575581 |
| MIL · G | 123468 | 0.6737902914 | 0.6335860685 |
| MIL · G | 123469 | 0.6733895067 | 0.6338699913 |
| MIL · G mean | | 0.6732641165 | 0.6340712060 |
| Hopfield | 123457 | 0.6510025397 | 0.6029312756 |
| Hopfield | 123458 | 0.6483377789 | 0.6037712136 |
| Hopfield | 123459 | 0.6527180537 | 0.6077985935 |

Mean Hopfield HOLD: **0.6048336942**. See the [G release](docs/G_RELEASE.md),
[historical STRING112 certification](docs/STRING112_CERTIFICATION.md) and
[Hopfield benchmarks](docs/HOPFIELD_CERTIFICATION.md). The paper reconstruction
and training command retains the historical paper recipe.
HOLD has informed development; these are development scores.

[Methods and results](docs/ORIGINAL_SOURCE_MODELS.md) ·
[Input inventory](docs/MODEL_INPUT_INVENTORY.md) ·
[Release model file map](docs/MODEL_FILE_MAP.md) ·
[MIL model](models/direct_mil.json) ·
[Hopfield model](models/asymmetric_hopfield.json) ·
[Current benchmarks](benchmarks/current.json) ·
[Model pipelines](docs/VIPER_MODEL_PIPELINES.md) ·
[Rebuild/train/predict/evaluate CLI](docs/TURNKEY_MODEL_CLI.md).

Historical releases: [October 4 Hopfield](docs/FROZEN_MODEL.md),
[October 4 MIL Family64](docs/FAMILY64_NO_CORUM_METHODS.md),
[September 27 Hopfield](archive/FROZEN_MODEL_20260927.md),
[September 25 Hopfield](archive/FROZEN_MODEL_20260925.md), and
[September 29 MIL](archive/FROZEN_DIRECT_MIL.md).

# RICO

RICO rebuilds MANTRA inputs and models as explicit VIPER stages.

## Rebuild storage

Run `uv sync --locked` to install VIPER with GCS, Hugging Face and Torch support.
By default, VIPER workflows can queue artifacts and source proofs for
`viper://rico/rebuild` in `gs://vp-7abedf2190d7f262fa7880e6b27ab921/viper`.
Ordinary GCS runs need no HF token or handoff settings. To keep a workflow
local, open it with `workflow(root, destination="local")`. For a local-only
checkout, set `storage.destination` to `"local"` in your working copy of
`viper.toml`. Explicit publication commands and experiments that specify
their own targets still use those targets.

For regional handoff, set `"repository": "pvd232/rico-rebuild-results"` in
the launcher's private handoff JSON. Save the association once for the
selected Google account and project, then check the public destination.

```sh
vp handoff configure pvd232/rico-rebuild ~/.config/vp/rico-rebuild.json
vp gpu rico-rebuild --plan
vp gpu rico-rebuild
# Run your experiment on the GPU, then release it from the launcher.
vp release gpu
```

VP binds the worker checkout to a
temporary GCS bucket. The continuation CPU reads the configured secret and
publishes to the [HF dataset](https://huggingface.co/datasets/pvd232/rico-rebuild-results).
Keep credentials out of the checkout.

**Handoff publishes the entire registered workspace inventory, including
artifacts written with `destination="local"`.** Review that inventory before
release. Resolving a cloud reference with `predict --run` can register
inputs and dependencies alongside the new output. For private work, skip
the public handoff by launching with `vp gpu . --no-handoff`.
This skips regional staging and HF publication. **Ordinary GCS publication
remains enabled** under the committed storage settings.

For a GPU smoke run with the production inputs already present, choose a new
output path in the bound checkout and run

```sh
python -m rico.commands.model_pipeline predict --split hold --output g_hold.npz
```

Both registered G and `predict --run <inference.json>` register the new NPZ
locally as `predictions/<sha256>.npz` when `VIPER_STAGING_BUCKET` matches
the VP staging bucket in `viper.toml`. A mismatch stops the write. The digest
comes from the file bytes. The public name never includes your local path.
The writer includes predictions, perturbation and gene IDs, split and
checkpoint digest. It skips labels and never scans historical files.
Without staging, prediction writes only the requested file. The separate
`smoke` command checks parity and does not register predictions.

The first executable plan is
`rico.plans.atlas_foundation.declare_atlas_experiment()`. It:

1. downloads the pinned 10.6 GB K562 GWPS H5AD from Figshare with a
   plan-pinned `aria2c` binary;
2. selects one ordered cell set with symmetric five-MAD bounds for log total
   counts, log detected genes, and top-20 count fraction;
3. writes a slim H5AD whose expression matrix is CP10K-normalized, transformed
   with `log1p`, and stripped of legacy layers and derived annotations.

Both models retain all supplied treated cells for the included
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

Current inputs and model choices are described in the
[input inventory](docs/MODEL_INPUT_INVENTORY.md) and
[methods](docs/ORIGINAL_SOURCE_MODELS.md). Historical experiment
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
