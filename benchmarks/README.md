# Benchmarks

[Current models](current.json) links the adopted MIL and Hopfield models to their
independently confirmed results and HOLD Pearson scores. Update this index when
a model is adopted; the model pointers remain the checkpoint authority.

Viper owns `BenchmarkSpec` and `BenchmarkResult`: fixed evaluation inputs,
metrics, criteria, and candidate/confirmation comparisons. It does not define
an automatic SOTA registry. `current.json` is a RICO index of adopted results.
A higher score alone does not promote a model.

Native declarations retain Viper's required
`benchmarks/<benchmark_id>.spec.yaml` path. Run results belong beside the
producing run under `experiments/`. The retained
[MIL specification](family64_no_corum_publication_20261004.spec.yaml) identifies
the published evaluation contract. Native execution writes the Hopfield
specification here when materializing its current plan.

Superseded Cluster64 declarations, the old `sota.yaml`, and its copied run result
are preserved in [archive/benchmarks](../archive/benchmarks/). Their bytes and
published storage references remain unchanged.
