# Static validation and focused tests

Focused audit suite: **27 passed**. Targeted Ruff: clean. Targeted Pyrefly: 0 errors.

| Scope | Python files | Ruff | Pyrefly |
|---|---:|---|---|
| Active | 335 ([list](active_python_files.txt)) | Exit 1: one pre-existing unrelated I001 in `experiments/mil_residual_20261221/control_identity.py`; no audit-file findings ([report](ruff_active.txt)). | Exit 1: 125 existing errors, 37 warnings not displayed; no `process_prior_audit` findings ([report](pyrefly_active.txt)). |
| Archive | 53 ([list](archive_python_files.txt)) | Exit 1: 629 pre-existing findings ([report](ruff_archive.txt)). | Exit 1: 621 existing errors, 73 warnings not displayed ([report](pyrefly_archive.txt)). |

The full scans are retained unchanged for review. Repository-wide scans are not clean; targeted checks validate the audit changes, not unrelated active or historical code.
