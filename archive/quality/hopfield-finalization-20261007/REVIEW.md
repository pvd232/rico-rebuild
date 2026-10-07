# Current model finalization checks

The current Hopfield pointer selects three independently confirmed native
checkpoints. MIL retains its previously confirmed native checkpoint. Tests bind
the current index to saved measurements, checkpoint/prediction hashes, exact
candidate/confirmation comparisons and verified cloud references.

## Active Python

All 286 repository-owned active Python files were formatted and checked at their
actual paths. The sequence was Ruff import fixes and formatting, Pyright,
affected tests, final non-mutating Ruff format/lint, then Pyrefly.

| Check | Exit code | Findings |
|---|---:|---:|
| Pyright | 0 | 0 errors |
| Affected pytest | 0 | 84 passed |
| Ruff format | 0 | 0 files requiring formatting |
| Ruff lint | 0 | 0 findings |
| Pyrefly | 0 | 0 errors; 40 suppressed warnings |

[commands.json](commands.json) retains exact commands and exit codes.
[active-files.txt](active-files.txt) retains the complete file list. Full stdout
and stderr reports accompany each command. [smoke.json](smoke.json) records CPU
checkpoint loading, hash checks and scoring for all four selected checkpoints.
The CPU/GPU score differences are at most 2.22 × 10⁻¹⁶.

## Archived Python

The separate 49-file archive scope retains its existing findings. These scans
failed; their findings match the preceding certification source-check reports.

| Check | Exit code | Findings |
|---|---:|---:|
| Ruff format | 1 | 37 files requiring formatting |
| Ruff lint | 1 | 629 findings |
| Pyrefly | 1 | 528 errors |

[archive-files.txt](archive-files.txt) lists every archived file. The full
`archive-*` reports retain all diagnostics. Source rules, diagnostic severities,
exclusions and warning behavior remain unchanged.

## Runtime correction and scope

The first local Pyrefly invocation queried global Miniconda dependencies and
reported 11 findings. Its complete reports are preserved under
[unactivated-runtime](unactivated-runtime/). Activating the declared project
`.venv` and repeating the complete sequence produced the active results above.
A post-run remote scan from an unactivated shell reported 21 NumPy/Pandas type
identity errors; [the full report](remote-pyrefly-unactivated.txt) is retained.
The remote setup reports also retain the initial missing-tool/dependency repairs.

The new certification documents and changed test docstrings pass the prose
checker. The broader methods documents retain earlier style findings in
[prose.txt](prose.txt). [links.json](links.json) checks all 145 local document
links. Native measurement evidence is linked from
[the benchmark summary](../../../docs/HOPFIELD_CERTIFICATION.md).

Prepared-input training and inference are confirmed. This run reused completed
original-source representation fits. A fresh raw-source reconstruction and
control-bank refit through the orchestration command remain outside its tested
scope. [resources.json](../../../experiments/hopfield_certification_20261007/resources.json)
confirms every GPU instance stopped and zero reservations.
