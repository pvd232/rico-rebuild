# RGP-PB-11 validation

Implements RGP-REQ-13 in the [VIPER contract](https://github.com/pvd232/viper/blob/rgp/pb09-prepared-publication/contracts/run-graph-republication.md). Base: `cd81561d331f9d0a5fed7d16cc1892abffd0611a` (RICO #26).

Registration now owns the single request-reading loop; its existing report checker accepts those bytes and parsed settings. Each distinct pointer is hashed once per invocation. Preparation parses and hashes the same pointer bytes. Reports, predictions, saved requests, original model pointers, and inference remain unchanged.

## Checks

The RICO `.venv` ran with the VIPER task checkout on `PYTHONPATH` and Pyrefly's search path, matching the existing graph-publication workflow. Target-path import fixes and formatting preceded validation.

- `pyrefly check --search-path /Users/machina/Developer/ChatGPT/viper-publication-final-20261017/src tools/graph_publication tests/test_graph_publication.py`: exit 0, zero errors.
- `python -m pytest -q tests/test_graph_publication.py`: exit 0, 38 passed in 2.52s.
- `ruff check --select D tools/graph_publication tests/test_graph_publication.py`: exit 0.
- `ruff format --check tools/graph_publication tests/test_graph_publication.py`: exit 0, five files formatted.
- `ruff check tools/graph_publication tests/test_graph_publication.py`: exit 0.
- Repository-wide active scans: 294 files, Ruff and Pyrefly both exit 0, zero errors. Full reports: [Ruff](active-ruff.log.gz), [Pyrefly](active-pyrefly.log.gz), [file list](active-files.json).
- Separate archive scans: 49 unchanged files, Ruff exit 1 with 629 findings; Pyrefly exit 1 with 530 errors. These historical files and checker settings were not changed. Full reports: [Ruff](archive-ruff.log.gz), [Pyrefly](archive-pyrefly.log.gz), [file list](archive-files.json). Archive validation does not pass.

## Measurement

On the same four-model synthetic registration fixture, twenty alternating baseline/candidate calls produced byte-identical registration output. Filesystem-open counters observed request reads **12 → 4**, pointer reads **4 → 2**. Median elapsed time: **0.960 → 0.657 ms**. This is a small local saving, not a model-runtime improvement.

Production change in `checks.py`: **+41/-38, net +3 lines**. The existing report helper now handles one request; no persistent cache or new framework was added. Tests cover exact output bytes, altered request bytes, pointers, predictions, checkpoint/expected identities, tolerance, environment, model identity, missing reports, source-root coverage, and stable saved addresses.

Local validation is complete. Independent review and merge remain pending; GitHub supplies current PR state.
