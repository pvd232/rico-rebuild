# Model input boundary review

## Scope

The active Hopfield graph consumes independent response, query, validation,
Family64, catalog and split artifacts. The split is applied by `select_family64`;
`assemble_inputs` checks identity order before constructing model inputs.
Historical conversion is in `archive/source/historical_model_inputs_20261006/tools/migrations/hopfield_inputs.py`. The three-source
ablation and superseded transfer runners are archived.

MIL numerical implementation remains in `src/rico/domain/mil/`.
Its source README maps teacher, query, graph, decoder, objectives and training.
MIL stages and plan remain under `stages/mil/` and
`plans/mil.py`.

## Review findings and resolution

- Removed obsolete three-source options from the active plan and publication command.
- Updated every active caller of the plan and alignment API; historical runners
  retain their source-pinned references in the archive.
- Corrected current Hopfield configuration defaults to the adopted temperature 0.075.
- Required an explicit supervised-partition name for Family64 alignment.
- Preserved duplicate/overlap rejection, canonical catalog-byte verification,
  exact supervised membership, and row-order validation.
- Rejected embedded legacy Family64 fields in canonical response/query inputs.
- Retained conservative Viper validation roles from the authenticated source bundle.
- Kept checkpoint schemas, numerical training, control-state prediction, metrics,
  active model pointers, and published receipts unchanged.

## Validation

On the L4 environment:

`python -m pytest -q tests/test_family64_transfer.py tests/test_hopfield_family_sources.py`

Result: **7 passed**. Tests cover alignment, split leakage, overlap, separately
named partitions, response/control preservation, ordering errors and stage order.

Focused Ruff checks (`E4,E7,E9,F`) passed. Changed modules compiled successfully.

The new conversion and stage functions were also executed against real frozen
inputs. Recursive exact comparisons passed for every tensor and value in the
response bank, query inputs and validation truth against the published Viper run.
See [verification receipt](../archive/reports/model_input_boundaries/verification.json).
Training was not repeated; the numerical model implementation is unchanged.

## Full static analysis

Ruff 0.13.3 and Pyrefly 1.3.2 were run across the repository. Pyrefly used
the L4 Python environment and the installed pinned Viper source. Its settings
came from the existing `tool.pyright` section; no new suppressions were added.

The changed production modules pass both tools. All changed active files pass
Pyrefly. The diagnostic sweep runner retains its existing Ruff C901 complexity
finding. The seven regression tests passed again after adding concrete Viper,
Family64 and stage-context types and correcting heterogeneous result typing.

The full active source tree retains **989 Ruff findings** and **619 Pyrefly
errors**. Main at `d17ed866` had **667 active-source Pyrefly errors**. Comparing
path, error kind and description found **zero new active-source type errors**.
Archived experiments and historical tools contribute additional findings.

See [machine-readable results](../archive/reports/model_input_boundaries/static_checks.json).
The optional test dependencies now include Pyrefly.
