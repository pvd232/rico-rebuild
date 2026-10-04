# Model input boundary review

## Scope

The active Hopfield graph consumes independent response, query, validation,
Family64, catalog and split artifacts. The split is applied by `select_family64`;
`assemble_inputs` checks identity order before constructing model inputs.
Historical conversion is in `tools/migrations/hopfield_inputs.py`. The three-source
ablation and superseded transfer runners are archived.

MIL numerical implementation remains in `src/rico/domain/shared_program/`.
Its source README maps teacher, query, graph, decoder, objectives and training.
MIL stages and plan remain under `stages/shared_program/` and
`plans/shared_program.py`.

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
See [verification receipt](../reports/model_input_boundaries/verification.json).
Training was not repeated; the numerical model implementation is unchanged.
