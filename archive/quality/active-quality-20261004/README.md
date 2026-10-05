# Active Python review

The [release summary](release/summary.json) checks all 194 active Python files
and all 45 archived Python files. Each scope retains a complete file list,
full diagnostic reports, stderr, commands, exit codes, and finding counts.
Compressed reports contain the complete JSON output.

| Scope | Ruff | Pyrefly |
|---|---|---|
| Active source, tests, and tools: 194 files | Exit 0; 0 findings | Exit 0; 0 findings |
| Historical source snapshots: 45 files | Exit 1; 629 findings | Exit 1; 527 findings |

The [ordered checks](release/checks.json) ran production-source Pyright,
the complete test suite, Ruff's format check, and Ruff's lint check. All four
returned exit 0. Tests: 205 passed, 1 skipped because CUDA was unavailable.
[Tool entry-point checks](release/tool-startup.json) exercised `--help` for all
20 retained command-line tools; all returned exit 0. These checks performed
no training, cloud publication, or prediction replay.

Metric computation now belongs to `rico.metrics`; differentiable objectives
belong to `rico.loss`. Correlation reductions retain their distinct numerical
conventions. A regression test checks that response correlation preserves its
float64 input arrays. Source-schema tests check provider evidence and witnessed
signaling edges.

Input compilers use typed inputs and normal module imports. Their large entry
points delegate source resolution, edge compilation, serialization, and coverage
checks to private functions. Runtime dependencies directly imported by RICO are
declared in `pyproject.toml`; test-only YAML support belongs to the test extra,
and GO-CAM's RDF parser belongs to the inputs extra.

The [removal manifest](../retired-runners-20261004/removed-files.txt) records
obsolete runners, prototypes, and workflows. Earlier report directories retain
intermediate failed scans. Archived source snapshots and scientific measurement
records were not edited to satisfy source-quality checks. The
[source hashes](release/source-sha256.json) identify every checked Python file.
