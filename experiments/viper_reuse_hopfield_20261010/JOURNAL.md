# Verified Hopfield stage reuse

Status: MPS baseline/candidate/reuse files match exactly; MPS does not match the
certified CUDA arrays exactly. Matched-runtime L4 confirmation is pending.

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
Both active scans returned exit code 0; both archived scans returned exit code 1.

The unrelated pre-existing `.vscode/settings.json` edit is preserved and excluded
from this experiment's commits. Timing and regression measurements remain
unexecuted at this initialization checkpoint.

## 2026-10-10: measured result

The [result summary](results.json) and full [baseline](diagnostics/baseline_mps.json)
and [candidate](diagnostics/candidate_mps.json) reports retain timings, independently
verified run references, all six comparisons, and reuse receipts. The successful
prediction bytes remain in the immutable local Viper store referenced by those
reports. The generated experiment directories retain frozen plans and terminal
records, including unsuccessful attempts; none were discarded.

| Implementation and completion | Full run seconds |
| --- | ---: |
| Pinned Viper, executed | 10.605995 |
| Pinned Viper, executed | 11.517405 |
| Automatic-index candidate, executed | 9.928801 |
| Automatic-index candidate, reused | 4.660807 |
| Automatic-index candidate, reused | 4.856486 |
| Automatic-index candidate, reused | 4.674882 |

The pinned implementation's median is 11.061700 seconds; the three reuse runs'
median is 4.674882 seconds. Reuse saves 6.386819 seconds, or 57.74%, relative to
that pinned median (2.37 times faster). Relative to the candidate's one fresh
execution, reuse saves 5.253919 seconds, or 52.92%. These are small local samples,
not an estimate of training speed or a statistically established first-run gain.
The timer includes planning, input capture, execution or reuse, output publication,
run verification and candidate catalog registration. It excludes the additional
independent verification, restore and comparison performed by this checker.
The completed measurement intervals did not overlap.

All six compressed prediction files are byte-identical across both baseline
executions, the candidate's execution and its three reuse runs. Every reuse
receipt names the candidate's first executed run, rather than growing a chain of
reused runs. No manual catalog refresh was performed.

The MPS mean HOLD PearsonDelta is 0.6048336936503871, versus certified
0.6048336942166473: a difference of -0.0000000005662602. All three seeds and both
TUNE/HOLD splits met the former score and prediction tolerances; gene and
perturbation order matches exactly. The largest MPS/CUDA prediction difference
is 0.000003159046173095703. That device arithmetic difference is identical under
both Viper implementations and is separate from byte-exact reuse. This is not
certification parity. The earlier `passed` summary used the wrong acceptance
standard and is superseded by the zero-tolerance reports below.

The experiment source is `269c87f38c5eb97647666336b841ae54ba6e9ba7`.
Pinned Viper is `a6bc9452a04796fa17397896903bdc13e8afd8bb`; the candidate source is
published as `09b4e66234fad073473715fb9a988fd8e0c5ae06`. The baseline used the
installed package; the candidate used its inspected local source through
`PYTHONPATH`. Package versions alone do not distinguish those implementations.
The project dependency pin, production model pointer and benchmark certification
remain unchanged. No training, source-input rebuild or cloud execution occurred.

Commands from the project environment:

```sh
python -u -m experiments.viper_reuse_hopfield_20261010.run_check --label baseline --device mps --repeats 2
PYTHONPATH=/Users/machina/Developer/ChatGPT/viper/src python -u -m experiments.viper_reuse_hopfield_20261010.run_check --label candidate --device mps --repeats 4
```

Viper validation: Pyright zero errors; 537 fast tests and 189 integration tests
passed; final Ruff formatting and lint passed. After the final documentation
edit, Pyright, 36 documentation/architecture tests and final Ruff checks passed
again. The architecture checker now accepts external NumPy reconstruction
imports while still rejecting imports of Viper-owned private helpers.

## 2026-10-10: strict parity and retained CUDA execution

The checker now requires identical prediction dtype and bytes, exact ordered
axes and exact CPU scores. One-bit changes, signed-zero changes and dtype
changes fail. Failed comparisons produce a nonzero exit after retaining the
measurement and timing. Reference prediction files are hash-checked before
execution, as well as prepared inputs and checkpoints. Saved reports can be
rechecked without another model forward; the original reports remain intact.

The adapter accepts CUDA and synchronizes its compute timer. CUDA plans name
one NVIDIA L4, matching the original certification host. Production model,
Viper dependency pin and source-input pointers remain unchanged.

Local validation: Pyright zero errors; 13 experiment tests passed and one CUDA
test skipped because the local host has no CUDA device. Final Ruff formatting
and lint checks passed. The MPS checkpoint test ran successfully on the host.
The first Pyright attempt found four NumPy keyword typing errors in new tests;
explicit named axes repaired them, and the complete sequence passed afterward.

The original L4 was started for a same-host CUDA comparison. Its retained
runtime is Python 3.13.15, Torch 2.14.0+cu130, CUDA 13.0 and NumPy 2.5.3.
Its installed Viper source is the exact baseline `a6bc9452`. Existing certified
predictions and checkpoints remain untouched. Final CUDA results are pending.

The first matched-runtime CUDA measurements produced exact certified arrays
under both Viper versions. Linux CPU scoring produces mean HOLD
0.6048336942166479 from both the new and retained arrays; the published score is
0.6048336942166473. Inspection of `rico.metrics.pearson_delta` established that
certification scores on CPU, not CUDA, with one Torch thread under Viper's
reproducible runtime. The checker parent had six threads. One-thread CPU scoring
reproduces all six published scores exactly. A diagnostic CUDA-scoring probe
failed the published-score check and remains retained; it used the wrong metric
backend, not different predictions.

The final checker uses the original one-thread CPU metric, restores the caller's
thread count even if scoring fails, and requires exact published TUNE/HOLD
scores. Rechecking performs no new forward pass. Raw timing reports keep their
original six-thread CPU readouts. The intermediate CUDA-scoring option is removed.
