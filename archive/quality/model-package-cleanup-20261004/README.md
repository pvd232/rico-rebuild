# Active model package cleanup — 2026-10-04

The installed Hopfield package contains its current encoder and asymmetric
recipe. Generic training, loading, readout, types, and package re-exports are
archived outside `src/`. MIL imports no archived implementations. Removed routes
include biological/unified identity replacements, annotation graph variants,
learned graph proxies, process propagation, evidence-shared fallback, loading
conditioners, and auxiliary gene supervision. Affine regulatory context is the sole supported MIL route; packed graph
attention calls it directly without the old routing dispatcher. Historical architecture fields in current checkpoints
are validated against the supported architecture; they dispatch no alternate code.

The numerical architecture retains its current parameters. The complete control
predictor was not edited. Historical source and superseded benchmark declarations
are retained under `archive/source/model_packages_20261004/` and
`archive/benchmarks/`. Byte comparisons verify every relocated benchmark file.

Metrics now belong to `src/rico/metrics/hopfield/objective.py` and
`src/rico/metrics/mil/objective.py`. Active consumers use those paths. Old metric
modules and model helper re-exports have no compatibility shims. Experiments for
removed choices and their development tools are outside active collection.

`benchmarks/current.json` indexes current model pointers and confirmed results.
It is a RICO convention. Viper defines fixed benchmark specifications and
independent confirmation receipts; it has no automatic SOTA pointer schema.
The current native MIL declaration retains its required path. Published model
pointers and execution receipts were not changed.

## Validation

- 99 focused tests passed: objective equations/gradients, model construction and
  reload, current architecture rejection, metric calls, active plans, capacity
  checks, graph encoding, stopping, and benchmark receipt/schema checks.
- Focused Pyright: 12 files, exit 0, zero diagnostics (`pyright.focused.json`).
- Changed-file formatting: 43 files, exit 0 (`format.changed-files.txt`).
- Broader changed-file lint failed; broader Pyright failed with 410 diagnostics.
  These gates are not reported as passed. Full active scans add zero diagnostics
  compared with the inspected baseline. Existing source quality debt remains.
- No CUDA training or published checkpoint replay was performed for this cleanup.

| Full scan | Before findings | After findings | Exit after |
|---|---:|---:|---:|
| Active Ruff | 3,595 | 3,396 | 1 |
| Active Pyrefly | 2,946 | 2,840 | 1 |
| Archived Ruff | 14,133 | 14,550 | 1 |
| Archived Pyrefly | 5,873 | 6,314 | 1 |

Both scopes failed. Active scans cover 291 existing files; archived scans cover
447. Deleted paths are omitted; relocated files remain in the archived scope.
Complete manifests and diagnostics are retained for before, intermediate, and
final scans. Large JSON reports use gzip; decompression restores their exact
original bytes. Exclusions, diagnostic rules, and severities are unchanged.

The comparison counts path/code/message tuples with multiplicity, ignoring line
movement. Active code adds zero Ruff or Pyrefly findings, with 199 fewer lint and
106 fewer type findings. These reductions include code moved out of the active
scope. Archived scans add 634 Ruff and 563 Pyrefly diagnostics and remove 217 and
122 respectively: archived source snapshots retain historical imports and are
not runnable against the current installed package. Historical code is not
rewritten to make those imports valid. The full archived failures remain visible
in `comparison.json` and the retained reports.

This cleanup and the preceding objective repair do not complete the detailed
numerical review of every training and inference function in both models.
