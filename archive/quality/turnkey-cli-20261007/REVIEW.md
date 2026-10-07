# Turnkey CLI integration review

Base: `4dd289fc9155eeb1f9e1f5a313ce93ea6876d03d`. Scope: the new reconstruction,
control-bank and prediction commands/stages, STRING parser relocation, direct
callers, focused tests and CLI documentation. The pre-existing VS Code settings
edit is excluded. Numerical builders, model architectures, frozen checkpoints
and benchmark pointers are unchanged.

The reconstruction runner connects existing commands using native Viper
references. Each completed command and training seed has a completion record.
Resume checks configuration/input bindings before using those records. Training
and a control-bank refit are explicit options. Final assemblies bind the zero
expression-shift artifact while keeping the dedicated control predictor.
STRING aliases and links are selected by their stage names, not mapping order.

Reviewed the source handoffs, file/role names, failure/resume behavior, training
publisher return shapes, strict checkpoint loading, and prediction/scoring
separation against the existing owners. Repaired the relative-root bank-request
path, typed output iteration, prediction overwrite preflight and mapping-order
sensitivity. Tests observe downstream interruption, completed-seed reuse,
changed settings, hash failure and biological-axis mismatch. No unresolved
blocking findings in the integration scope.

## Checks

- Ruff import fixes and formatting were run at the actual changed paths before
  type checks/tests. Initial Pyright found five implementation errors; they were
  repaired. The initial Pyrefly invocation queried the global interpreter; it
  was corrected to use `.venv/bin/python`, without changing diagnostic rules.
  Remaining introduced annotation errors were repaired. Initial reports are in
  `initial/`.
- Final Pyright: exit 0, zero findings.
- Focused pytest: exit 0, 56 passed. Tests construct real source-reconstruction
  declarations with external execution replaced by fixtures; no numerical
  rebuild is implied by that result.
- Active Ruff format, Ruff check and Pyrefly: exit 0 on all 286 Python files;
  zero lint/type findings. Full file lists and reports are retained.
- Archive Ruff format, Ruff check and Pyrefly: exit 1 on 49 archived Python
  files; 629 Ruff and 528 Pyrefly findings. Counts match the previous
  `mil-string112-promotion-20261007` reports. Archived Python bytes are unchanged.
- CPU smoke: all four current checkpoint hashes and finite states pass; saved
  prediction hashes pass and HOLD scores reproduce within 1e-12. No new forward
  passes, model training or GPU allocation. See `smoke.json`.

Verdict: integration accepted within the requested lightweight scope. A fresh
original-source numerical execution and a new GPU inference parity comparison
were deliberately not performed. The tests and smoke result do not establish
fresh rebuild parity or a new scientific result.
