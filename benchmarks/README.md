# Benchmarks

[Current models](current.json) links the adopted MIL and Hopfield models to their
saved results, verification status and HOLD Pearson scores. Update this index when
a model is adopted; the model pointers remain the checkpoint authority.

Viper owns `BenchmarkSpec` and `BenchmarkResult`: fixed evaluation inputs,
metrics, criteria, and candidate/confirmation comparisons. RICO maintains
its index of adopted results in `current.json`.
The frozen choice uses all-treated FIT/TUNE OT anchoring and zero added control
correction. MIL seed 123464 has HOLD **0.6244887105**; Hopfield's three-seed mean
is **0.6048337243**. Seed 123457 remains the canonical Hopfield checkpoint.
[Saved direct results](../experiments/treated_qc_ablation_20261006/results.json)
supply these scores. Independent confirmation and replay have not been run for
these checkpoints. Previous Viper declarations remain historical records.

Native declarations retain Viper's required
`benchmarks/<benchmark_id>.spec.yaml` path. Run results belong beside the
producing run under `experiments/`. The retained
[MIL specification](family64_no_corum_publication_20261004.spec.yaml) identifies
the published evaluation contract. Native execution writes the Hopfield
specification here when materializing its current plan.

Superseded Cluster64 declarations, the old `sota.yaml`, and its copied run result
are preserved in [archive/benchmarks](../archive/benchmarks/). Their bytes and
published storage references remain unchanged.
