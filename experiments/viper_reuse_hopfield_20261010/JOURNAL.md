# Verified Hopfield stage reuse

Status: initialized, measurements unexecuted.

## Objective and procedure

Reload the three certified `asymmetric_hopfield_all_treated_ot_20261007`
checkpoints with their saved FIT response bank, donor keys, Family64 queries,
shifts and TUNE-selected retrieval policies. Compare TUNE/HOLD predictions with
the retained certification files. Compare the pinned Viper implementation with
the automatic-catalog candidate on the same local device, then time repeated
verified reuse without manual catalog refresh. Keep all completed predictions
in immutable Viper run snapshots. Never train or reconstruct source inputs.

The reference HOLD scores are 0.6029312755729538, 0.6037712135895118 and
0.6077985934874782. Their mean is 0.6048336942166473. A local CPU/MPS readout
may differ from the retained CUDA readout; compare those differences separately
from exact baseline/candidate/reuse agreement on the same device.

## Implementation scope

`prediction_stage.py` implements a checkpoint-only local-device adapter using
the existing encoder and retrieval functions. `run_check.py` verifies all input
hashes, executes or reuses that stage, records timings immediately, checks each
seed and split, and writes a machine-readable diagnostic. Production model,
training, scoring, input and benchmark pointers remain unchanged.

## 2026-10-10: source validation

The project `.venv` owns these commands. Ruff import fixes and formatting ran
on all three experiment Python files, followed by `pyright src
experiments/viper_reuse_hopfield_20261010`, the experiment pytest file, and final
non-mutating Ruff checks. Pyright reported zero errors; all three tests passed;
both final Ruff checks passed.

The first MPS attempt stopped while loading prepared inputs: unused float64
statistics cannot be transferred to MPS. No model forward pass completed.
The adapter now loads saved tensors on CPU and moves only the float32 tensors
used by inference to the requested device. The regression test exercises both
CPU and MPS with unused float64 statistics present. The runner now uses the
repository's existing Git-source helpers to normalize SSH origins within the
execution process, without changing the configured remote.

After these repairs, Pyright reported zero errors, all four tests passed, both
final Ruff checks passed, and the active-source Pyrefly scan reported zero errors.

Repository-wide reports cover 289 active and 49 archived Python files. Active
Ruff and Pyrefly passed with zero findings/errors. Archived Ruff failed with
629 findings and archived Pyrefly failed with 528 errors. The archived files
are unchanged and outside this inference-check increment. Full reports and
the exact checked file lists are retained under `diagnostics/`.

The unrelated pre-existing `.vscode/settings.json` edit is preserved and excluded
from this experiment's commits. Timing and regression measurements remain
unexecuted at this initialization checkpoint.
