# Benchmarks

[Current models](current.json) identifies the frozen MIL and Hopfield checkpoints,
their measurements and verification status. Model pointers remain the checkpoint
authority.

MIL uses all-treated OT, aligned control Family64 supervision and STRING112:
seed **123464**, TUNE **0.6628920543**, HOLD **0.6245667841**. Hopfield uses
its confirmed all-treated OT checkpoints, with three-seed mean HOLD **0.6048336942**
and canonical seed **123457**. Both use zero added expression correction.
[Current methods](../docs/ORIGINAL_SOURCE_MODELS.md) describe these choices.
These are saved development measurements. The native MIL counterpart passed
[Viper independent confirmation](../docs/STRING112_CERTIFICATION.md), with HOLD
**0.6245667841** and exact model/prediction agreement between native executions.
The independently confirmed native checkpoint is the current MIL model.
The earlier direct checkpoint is [archived](../models/archive/direct_mil_string112_direct_20261006.json).
All three current Hopfield checkpoints passed independent confirmation with
exact model and HOLD-prediction agreement. Separate TUNE/HOLD inference also
matches exactly. The [Hopfield benchmark summary](../docs/HOPFIELD_CERTIFICATION.md)
links all three official results and their cloud publication records.

Viper owns `BenchmarkSpec` and `BenchmarkResult`: evaluation inputs, metrics,
criteria and independent candidate/confirmation comparisons. Native declarations
use `benchmarks/<benchmark_id>.spec.yaml`; execution results belong beside their
producing runs under `experiments/`. The current MIL declaration is
[mil_string112_certification_20261006.spec.yaml](mil_string112_certification_20261006.spec.yaml).
Its [official result](../experiments/mil_string112_certification_20261006/runs/mil_string112_certification_20261006/01M49ZW4M1H2RX8QM447KP45C7/benchmark.result.yaml)
records `status: verified`.

Earlier declarations live in [archive/benchmarks](../archive/benchmarks/).
The [cleanup inventory](../archive/migrations/string112-freeze-cleanup-20261006.json)
records their destinations and unchanged hashes. Completed run records and
published cloud references retain their original identities.
