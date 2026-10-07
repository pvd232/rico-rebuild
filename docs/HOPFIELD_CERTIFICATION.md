# Hopfield benchmark confirmation

The current Hopfield checkpoints are the native Viper runs for seeds **123457–123459**.
Each passed independent execution of training, TUNE selection, retrieval and HOLD
evaluation. Model and HOLD-prediction artifacts agree exactly between candidate
and confirmation. Separate checkpoint inference also reproduces TUNE and HOLD
predictions exactly.

| Seed | TUNE Pearson delta | HOLD Pearson delta | Official Viper result |
|---|---:|---:|---|
| 123457 | 0.6510025397 | 0.6029312756 | [verified](../experiments/hopfield_certification_20261007_123457/runs/expanded/01M4BH409N8ZZ76H8JTH7S4T74/benchmark.result.yaml) |
| 123458 | 0.6483377789 | 0.6037712136 | [verified](../experiments/hopfield_certification_20261007_123458/runs/expanded/01M4BHCC349WRYGWDQ6E3KEEF7/benchmark.result.yaml) |
| 123459 | 0.6527180537 | 0.6077985935 | [verified](../experiments/hopfield_certification_20261007_123459/runs/expanded/01M4BHKJJ0X76JPKMZ9CPHJ7QN/benchmark.result.yaml) |

**Mean HOLD: 0.6048336942.** Canonical seed: **123457**. TUNE selects the
checkpoint and retrieval policy within each seed. HOLD has informed development;
these are development scores.

## Inputs and execution

The runs use all-treated OT, the existing 10,576-control reference, main Family64,
and zero added expression correction. Native hash-checked downloads supply the
six prepared training inputs and separate benchmark split/truth. The completed
original-source representation fits, keys, teacher and calibration are reused.
The encoder is trained afresh for both candidate and confirmation.

All three native runs reproduce the preceding fresh training check’s prediction
arrays exactly. The earlier October 6 checkpoints remain in the
[archived pointer](../models/archive/asymmetric_hopfield_all_treated_ot_20261006.json).
The current checkpoints replace those earlier weights; the previous and current
mean HOLD scores differ by approximately 3.01 × 10⁻⁸.

Source commit: `5f518182e3d2fdb8a5229527664091e28780c778`.
Viper revision: `a6bc9452a04796fa17397896903bdc13e8afd8bb`.
The [runtime](../experiments/hopfield_certification_20261007/runtime.json)
records the L4 execution environment. The
[verification](../experiments/hopfield_certification_20261007/verification.json)
and [measurements](../experiments/hopfield_certification_20261007/results.json)
record the comparisons and scores.

## Selected files and storage

- [Model pointer](../models/asymmetric_hopfield.json): selected checkpoints, hashes, policies and each native benchmark.
- [Current benchmarks](../benchmarks/current.json): MIL and Hopfield results.
- [Prepared input manifest](../configs/inputs/hopfield.json) and [download bundle](../configs/inputs/hopfield_frozen_bundle.json): file locations, roles and hashes.
- [Native input references](../experiments/hopfield_certification_20261007_inputs/runs/frozen/01M4BH34VA83GDRGGCXCM98N7J/model_inputs.json): downloads consumed by the runs.
- [Artifact index](../experiments/hopfield_certification_20261007/artifact_index.json): selected outputs and verified cloud references.
- [Complete run archive](../experiments/hopfield_certification_20261007/snapshot_archive.json): immutable cloud object, SHA-256, generation and restore root for all native experiments, `.viper/store` and `.viper/runtime`.
- [Resource record](../experiments/hopfield_certification_20261007/resources.json): final GPU state and retained workspace.

Each seed’s `records/<seed>/publication.json` confirms cloud-file hashes and
verification of the published Viper run graph. Local copies retain the selected
checkpoints, TUNE/HOLD predictions and readable run records. Restore the complete
archive at its recorded root to inspect the original store-backed snapshots.

## Training, inference and evaluation

The [CLI recipe](TURNKEY_MODEL_CLI.md) covers source reconstruction, fresh
training, standalone prediction and CPU scoring. Current checkpoints pass the
CPU smoke command:

```bash
.venv/bin/python -m rico.commands.model_pipeline smoke
```

The certification reused completed source fits. A fresh raw-source reconstruction
and control-bank refit through the orchestration command remain outside this
run’s tested scope. MIL retains its independently confirmed STRING112 checkpoint;
fresh MIL training reproduced that checkpoint’s bytes exactly.
