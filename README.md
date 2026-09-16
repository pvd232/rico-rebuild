# RICO

RICO rebuilds MANTRA inputs and models as explicit VIPER stages.

The first executable plan is
`rico.plans.k562.atlas_foundation.declare_atlas_experiment()`. It:

1. downloads the pinned 10.6 GB K562 GWPS H5AD from Figshare with a
   plan-pinned `aria2c` binary;
2. selects one ordered cell set with a 15% mitochondrial ceiling and symmetric
   five-MAD bounds for log total counts, log detected genes, top-20 count
   fraction, and mitochondrial percentage;
3. writes a slim H5AD whose expression matrix is CP10K-normalized, transformed
   with `log1p`, and stripped of legacy layers and derived annotations.

The source is Figshare file `35773219` from the
[Replogle et al. processed Perturb-seq datasets](https://plus.figshare.com/articles/dataset/_Mapping_information-rich_genotype-phenotype_landscapes_with_genome-scale_Perturb-seq_Replogle_et_al_2022_processed_Perturb-seq_datasets/20029387).
VIPER verifies its expected byte count and SHA-256 before either build stage
runs.

Run the focused workspace tests:

    python -m pytest -q

After replacing the stage templates, commit the workspace and build a plan with
`viper.authoring.plan()`. Pass that plan directly to `viper.execution.run()`.

Benchmark specifications belong under `benchmarks/`.
