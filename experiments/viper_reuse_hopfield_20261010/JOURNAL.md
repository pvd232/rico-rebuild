# Verified Hopfield stage reuse

Status: CUDA baseline/candidate/reuse files match exactly, as do all certified
arrays and published scores. Active RICO and experiment tests passed. All 738
Viper test identities passed across fast, integration/live-GPU and release checks.

## Objective and procedure

Reload the three certified `asymmetric_hopfield_all_treated_ot_20261007`
checkpoints with their saved FIT response bank, donor keys, Family64 queries,
shifts and TUNE-selected retrieval policies. Compare TUNE/HOLD predictions with
the retained certification files. Compare the pinned Viper implementation with
the automatic-catalog candidate on the same local device, then time repeated
verified reuse after automatic catalog registration. Keep completed predictions
in immutable Viper run snapshots. Use retained checkpoints and prepared inputs.

The reference HOLD scores are 0.6029312755729538, 0.6037712135895118 and
0.6077985934874782. Their mean is 0.6048336942166479. A local CPU/MPS readout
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
statistics trigger an unsupported MPS transfer. The failure preceded model inference.
The adapter now loads saved tensors on CPU and moves only the float32 tensors
used by inference to the requested device. The regression test exercises both
CPU and MPS with unused float64 statistics present. The runner now uses the
repository's existing Git-source helpers to normalize SSH origins within the
execution process. The configured remote remains unchanged.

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
limited to repeated checkpoint inference; training and first-run speed require
separate measurements.
The timer includes planning, input capture, execution or reuse, output publication,
run verification and candidate catalog registration. It excludes the additional
independent verification, restore and comparison performed by this checker.
The completed measurement intervals ran sequentially.

All six compressed prediction files are byte-identical across both baseline
executions, the candidate's execution and its three reuse runs. Every reuse
receipt names the candidate's first executed run directly.
Automatic catalog registration supplied that original candidate.

The MPS mean HOLD PearsonDelta is 0.6048336936503871, versus the Mac CPU rescore
of certified arrays at 0.6048336942166473: a difference of
-0.0000000005662602. That rescore was previously mislabeled as the certified
mean; the model pointer and native verification record both give
0.6048336942166479. All three seeds and both
TUNE/HOLD splits met the original score and prediction tolerances; gene and
perturbation order matches exactly. The largest MPS/CUDA prediction difference
is 0.000003159046173095703. That device arithmetic difference is identical under
both Viper implementations and is separate from byte-exact reuse. The MPS
arrays fail bit-exact certification parity. The earlier `passed` summary used the wrong acceptance
standard and is superseded by the zero-tolerance reports below.

The experiment source is `269c87f38c5eb97647666336b841ae54ba6e9ba7`.
Pinned Viper is `a6bc9452a04796fa17397896903bdc13e8afd8bb`; the candidate source is
published as `09b4e66234fad073473715fb9a988fd8e0c5ae06`. The baseline used the
installed package; the candidate used its inspected local source through
`PYTHONPATH`. Source commits and import paths distinguish the implementations;
both report the same package version.
The project dependency pin, production model pointer and benchmark certification
remain unchanged. These local MPS runs used frozen checkpoints and prepared inputs.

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
execution, as well as prepared inputs and checkpoints. Saved reports reuse
completed predictions for comparison; the original reports remain intact.

The adapter accepts CUDA and synchronizes its compute timer. CUDA plans name
one NVIDIA L4, matching the original certification host. Production model,
Viper dependency pin and source-input pointers remain unchanged.

Local validation: Pyright zero errors; 13 experiment tests passed and one CUDA
test skipped on the local MPS/CPU host. Final Ruff formatting
and lint checks passed. The MPS checkpoint test ran successfully on the host.
The first Pyright attempt found four NumPy keyword typing errors in new tests;
explicit named axes repaired them, and the complete sequence passed afterward.

The original L4 was started for a same-host CUDA comparison. Its retained
runtime is Python 3.13.15, Torch 2.14.0+cu130, CUDA 13.0 and NumPy 2.5.3.
Its installed Viper source is the exact baseline `a6bc9452`. Existing certified
predictions and checkpoints remain untouched.

The matched-runtime CUDA measurements produced exact certified arrays
under both Viper versions. The published mean HOLD is 0.6048336942166479.
The retained raw CUDA reports already reproduce all six published scores.
Inspection of `rico.metrics.pearson_delta` established that
certification scores on CPU with one Torch thread under Viper's
reproducible runtime. The checker parent had six threads. One-thread CPU scoring
reproduces all six published scores exactly. A diagnostic CUDA-scoring probe
failed the published-score check and remains retained; it used the wrong metric
backend. Prediction bits remained identical.

The final checker uses the original one-thread CPU metric, restores the caller's
thread count even if scoring fails, and requires exact published TUNE/HOLD
scores. Rechecking reads completed prediction files. Raw timing reports keep their
original six-thread CPU readouts. The intermediate CUDA-scoring option is removed.

## 2026-10-10: matched L4 result

All six arrays have identical dtype and prediction bits to the certified files;
ordered perturbation and response-gene axes match. With the original one-thread
CPU scorer, each TUNE/HOLD score equals its published value exactly. The mean
HOLD is exactly 0.6048336942166479, matching the unchanged model pointer.

All six generated prediction files are byte-identical across the two baseline
executions, candidate execution and three reused runs. Each reuse receipt names
the first candidate execution (`4a7ae5e9...`). Automatic registration supplied it.

| Implementation and completion | Full run seconds |
| --- | ---: |
| Pinned Viper, executed | 22.101856 |
| Pinned Viper, executed | 18.833130 |
| Automatic-index candidate, executed | 20.505829 |
| Automatic-index candidate, reused | 11.324253 |
| Automatic-index candidate, reused | 11.296520 |
| Automatic-index candidate, reused | 11.302924 |

The baseline median is 20.467493 seconds; reuse median is 11.302924 seconds.
Reuse saves 9.164568 seconds (44.7762%; 1.8108 times faster). Relative to the
candidate's fresh execution, the saving is 44.8795%. This checkpoint-only
experiment measures avoided worker startup, device initialization and inference
with verification retained. Training and first-time model computation require
separate measurements. Measurement intervals ran sequentially.

All 299 active RICO tests passed on the L4 against candidate Viper. The final
experiment tests passed 16 cases, with only the MPS-only case skipped on Linux.
Viper's 537 fast tests and three packaging/generated-project checks passed on
macOS. All 198 integration/live-L4 test identities also passed.

The complete 996 MiB immutable store remains at
`/home/machina/rico-viper-parity-20261010/.viper/store`. Local copies retain the
frozen GPU plans, attempts and terminal records alongside raw and rescored
diagnostics. The original certification's retained inputs, checkpoints and
predictions are unchanged. All runs used its
retained checkpoints and prepared inputs. Model/dependency pointers retain their
starting values.

## Scoring provenance: recorded controls and the external checker

Claim: an exact-parity check must score the saved predictions with the certified
metric implementation, numerical runtime, CPU device and one-thread setting,
then compare each result with its published scalar.

Executed example: the saved CUDA-scoring diagnostic changes only the scoring
backend for the completed prediction files. Seed 123457 TUNE changes from
0.6510025396828003 to 0.6510025396828002; seed 123459 HOLD changes from
0.6077985934874782 to 0.6077985934874783. Each difference is
1.1102230246251565e-16. Prediction bits remain identical; the strict published
score check rejects this report. The final one-thread CPU rescore reproduces
all six published scores and mean HOLD 0.6048336942166479. The original raw
CPU readouts also match those scores. The correction changes the checker and
its verdict on the CUDA-scoring probe; certified weights, predictions and scores
retain their original bytes and values. Timed execution excludes these rescoring
operations.

The inspected certification path is:

```text
spec.yaml: one-thread reproducibility controls
-> metric worker: applies those controls
-> frozen pearson_delta.py: calls the CPU metric
-> metric receipt: records controls, code identity, inputs, runtime and scalar
-> Viper verification: checks controls and exact independent recomputation
```

The [original metric receipt](../hopfield_certification_20261007_123457/runs/expanded/01M4BH409N8ZZ76H8JTH7S4T74/attempts/2/metric_verification/evaluate_hopfield.pearson_delta.yaml)
records both Torch thread counts as one. Its frozen
[metric implementation](../../src/rico/metrics/pearson_delta.py) selects CPU.
Viper's metric worker applies the run's reproducibility controls and its verifier
checks the observed controls against the plan. These records supply the original
scoring provenance.

First unsupported connector: the experiment's external `prediction_comparison`
called a metric outside Viper's controlled worker. Its original comparison failed
to carry the recorded thread setting into the checker process. The experimental CUDA
scorer also selected a different metric device. The saved diagnostic above is the
counterexample: exact prediction bytes coexist with different published scores
when the checker changes the scoring backend.

Disposition: the checker integration gap is confirmed and repaired by the final
CPU/one-thread comparison and strict published-score gate. Viper's managed metric
path retains its recorded controls and exact recomputation checks.

A separate metadata limitation remains: the receipt's `backend: cuda` describes
the worker's compute environment. CPU scoring is expressed by the frozen metric
code. The typed receipt lacks a separate metric-device field. A reader who equates the
environment label with the metric's tensor device can choose the wrong rescorer.
The record supports reconstruction through code plus runtime evidence; a
self-describing metric-device declaration remains a separate framework decision.

## Final regression gates and retained evidence

The initial L4 pytest process retained 136 named passing tests before its SSH
output connection closed. Pytest then reported an internal `BrokenPipeError`.
The recovery runner excluded those 136 identities and saved its output on the VM.
All remaining 62 cases passed in 256.45 seconds, with exit code zero.
[The coverage check](diagnostics/viper_l4_coverage.json) compares both reports
with the collected 198-test inventory: every selected test has a passing result,
and the missing, unexpected and repeated sets are empty. The interrupted report,
resumed report, exit status, inventory, log and exact checker sources are retained.

Viper's final format and lint checks passed on the L4, with its tracked candidate
source unchanged at `09b4e662`. Its Pyright check passed before the tests. The
537 fast checks and three release checks passed locally; all 738 collected Viper
identities are covered. All 299 active RICO tests passed against candidate Viper.
The experiment passed 16 cases on each host, with the other host's device-only
case skipped. Final source quality checks passed for the active code. Archived
Ruff and Pyrefly scans remain failed at their recorded 629 findings and 528 errors.

The [abrupt-process-crash probe](diagnostics/catalog_crash_probe.json) exits after
deleting an old catalog projection inside its open transaction. The prior
projection remains byte-identical, SQLite integrity is `ok`, the writer lock is
released and the next registration succeeds. Existing tests cover key changes,
tampered outputs, writer contention, failed registration, recovered retries and
independent benchmark confirmation. These checks support the exercised failure
paths; arbitrary future edge cases remain outside the demonstrated coverage.

The L4 is confirmed `TERMINATED` after every check finished. Its disks retain the
complete immutable store and original certified workspace. Production model and
dependency pointers remain unchanged. The unrelated editor settings edit remains
outside the task commit.

The Viper test imports required MCP 2.2.0 and its missing dependencies in the
shared cloud test environment. Installation occurred after the saved scientific
measurements. Constraints preserved every pre-existing package version, including
Torch and NumPy. The frozen measurement receipts retain their original complete
environment identities; the test environment now includes the additional tools.
