# Repository requirements

## Static validation

Run Ruff and Pyrefly after every code change, across every repository-owned
Python file. Finish active source, tests, tools, and documentation scripts first.
Then check archived scripts as a separate scope. Retain both scopes.
Use the repository's configured rules and the project dependency environment.

Retain both full reports and the complete file list. Report their exit codes
and finding counts. A targeted check supplements the repository-wide scans.
Resolve regressions introduced by the change. Identify existing findings
explicitly; describe a failed scan as failed.

Preserve diagnostic coverage. Changes to exclusions, rule severities, ignored
diagnostics, or type-error baselines require a separately justified decision.
