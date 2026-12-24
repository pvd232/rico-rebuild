# Benchmarks

[Current models](current.json) identifies the frozen MIL and Hopfield checkpoints,
their measurements and verification status. Model pointers remain the checkpoint
authority.

MIL uses [G](../docs/G_RELEASE.md) at epoch 12. Native inference reproduced
the saved adjusted TUNE and HOLD predictions exactly for all three seeds.

| G seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|
| 123467 (default) | 0.6726125513 | 0.6347575581 |
| 123468 | 0.6737902914 | 0.6335860685 |
| 123469 | 0.6733895067 | 0.6338699913 |
| Mean | 0.6732641165 | 0.6340712060 |

Hopfield uses its confirmed all-treated OT checkpoints, with three-seed mean
HOLD **0.6048336942** and canonical seed **123457**. Both models use zero added
expression correction.
[October methods](../docs/ORIGINAL_SOURCE_MODELS.md) describe the previous release.
These are development measurements. The historical STRING112 model passed
[Viper independent confirmation](../docs/STRING112_CERTIFICATION.md), with HOLD
**0.6245667841** and exact model/prediction agreement between native executions.
The [October index](string112_20261007.json) retains its certificate.
The earlier direct checkpoint is [archived](../models/archive/direct_mil_string112_direct_20261006.json).
All three current Hopfield checkpoints passed independent confirmation with
exact model and HOLD-prediction agreement. Separate TUNE/HOLD inference also
matches exactly. The [Hopfield benchmark summary](../docs/HOPFIELD_CERTIFICATION.md)
links all three official results and their cloud publication records.

Viper owns `BenchmarkSpec` and `BenchmarkResult`: evaluation inputs, metrics,
criteria and independent candidate/confirmation comparisons. Native declarations
use `benchmarks/<benchmark_id>.spec.yaml`; execution results belong beside their
producing runs under `experiments/`. The October MIL declaration is
[mil_string112_certification_20261006.spec.yaml](mil_string112_certification_20261006.spec.yaml).
Its [official result](../experiments/mil_string112_certification_20261006/runs/mil_string112_certification_20261006/01M49ZW4M1H2RX8QM447KP45C7/benchmark.result.yaml)
records `status: verified`.

Earlier declarations live in [archive/benchmarks](../archive/benchmarks/).
The [cleanup inventory](../archive/migrations/string112-freeze-cleanup-20261006.json)
records their destinations and unchanged hashes. Completed run records and
published cloud references retain their original identities.
