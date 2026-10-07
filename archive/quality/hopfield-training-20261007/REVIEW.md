# Hopfield training checks, 7 October 2026

The current prepared-input training path, separate checkpoint inference and CPU
scoring were exercised for seeds 123457, 123458 and 123459. Source commit:
`8b10e74af50b6e264bb38bff77a85cb6dfa2ba8b`. Python source was unchanged.

The selected tests observe orchestration and resume behavior, Hopfield
publication/inference interfaces, and the objective used by training.

| Local check | Exit | Result |
| --- | ---: | --- |
| Pyright | 0 | 0 errors |
| Focused pytest | 0 | 48 passed |
| Active Ruff format check | 0 | 286 files; 0 changes required |
| Active Ruff lint | 0 | 286 files; 0 findings |
| Active Pyrefly | 0 | 286 files; 0 errors; 40 suppressed warnings |

[summary.json](summary.json), the complete [file list](active-files.txt), and the
full reports are retained here. Import fixes and formatting preceded type and
test checks; final Ruff checks were read-only. The first pytest invocation named
a nonexistent test file and exited 4 with 0 tests collected; its report is
retained as `pytest-initial.txt`. The corrected suite passed before remote work.

The same checks passed in the Linux GPU environment: Pyright reported 0 errors,
48 tests passed, Ruff format/lint passed, and Pyrefly reported 0 errors with
40 suppressed warnings. Their reports live in the
[experiment records](../../../experiments/hopfield_training_20261007/records/).

Archived Python was unchanged, so its scans were reused from the
[previous complete reports](../mil-full-training-20261007/summary.json).
That scope remains failed: 49 files, 37 requiring formatting, 629 Ruff findings
and 528 Pyrefly findings; each archived scan exited 1. Exclusions and diagnostic rules retain their existing settings.

The [run results](../../../experiments/hopfield_training_20261007/results.json)
record fresh training and exact TUNE/HOLD inference reloads. This exercise reused
prepared inputs and called existing numerical stage owners directly; original-source rebuilding and Viper independent confirmation remain outside
this exercise.
