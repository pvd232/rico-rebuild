# Viper model pipeline implementation review

Date: 2026-10-04. Implementation self-review against main ac8fbcf545154b0de326437f9129c08073780684 and the pinned Viper contracts.

## Architecture and artifact boundaries

The MIL and selected asymmetric Hopfield recipes each declare eight stages.
The plans own dependency edges, data roles, output schemas, metrics, and benchmark
bindings. Stage adapters own file access and serialization. Numerical functions
remain in domain and prior modules. The previous monolithic MIL adapter is
preserved in the adjacent archive with its archive-map entry.

The MIL teacher initializer exports weights, AdamW state, donor keys, and cell
visitation state. Predictor training restores these and continues alternating
teacher updates. Graph propagation, query projection, learned identity metrics,
program activity, decoding, and their loss terms share gradients and optimizer
steps within that training stage.

The selected Hopfield implementation was extracted from source revision
13bd59cdade0978dff9105ce6a91c83d14e69e45. Its query/donor views, gradient-norm loss
calibration, 180-update schedule, float32 TUNE selection, and readout grid are
preserved. Production modules import no experimental runners.

## Findings resolved

1. Viper imports stage implementations by source file. Relative stage imports
   failed native execution; stage adapters now use absolute package imports.
2. The historical Hopfield bundle includes TUNE truth. Its derived artifacts
   retain the validation role; FIT computations consume a separated FIT bank.
   HOLD response fields are rejected at import.
3. Teacher configuration initially inherited predictor settings. A dedicated
   CellTeacherConfig now identifies its seed and fixed 25-epoch initialization.
4. Response and control components now have explicit consumer edges and strict
   component schemas. Teacher continuation verifies input hashes, and proxy
   geometry verifies Family64 and graph observation hashes.
5. The archived generic Hopfield plan occupied the requested module name.
   The selected architecture uses plans/asymmetric_hopfield.py, preserving the
   archive mapping and the older numerical package.
6. Stage-recorded and artifact-recomputed Pearson declarations conflicted under
   one metric ID. MIL checkpoint selection calls the canonical function directly
   and records selection in training artifacts. Registered training loss and
   artifact-recomputed benchmark Pearson have consistent identities.
7. Direct CUDA parity requires the published CUBLAS_WORKSPACE_CONFIG=:4096:8
   before interpreter startup. This is documented; native runtime declarations
   retain deterministic enforcement.

## Validation evidence

| Check | Result | Receipt |
|---|---|---|
| Full selected MIL CUDA training with separated teacher initialization | All selected model tensors exactly equal; TUNE predictions max error 0; selected pass 6 | ../../reports/viper_components/mil_gate.json |
| Native Viper Hopfield execution through donor and query embeddings | All eight parameter tensors exactly equal; identical epoch-60/topk-1600/fixed_055 selection; TUNE predictions max error 0 | ../../reports/viper_components/hopfield_gate.json |
| Actual HOLD inference adapters | Predictions max error 0 for both models; MIL Pearson delta 0.6230215662130288; Hopfield 0.5959141545978965 | ../../reports/viper_components/inference_gate.json |
| Complete final benchmark plans | Both ready; 102 checks per model; zero failures; source d4a07f66 | ../../reports/viper_components/plan_preflight.json |
| Focused publication/layout, MIL contract, and Hopfield geometry tests | 10 passed in 6.31 seconds | tests/test_mil_publication_layout.py; tests/test_shared_program_contract.py; tests/test_hopfield_training_geometry.py |
| Canonical MIL selection callback | Import and numerical calculation passed after metric declaration fix | rico.metrics.pearson_delta |

The MIL numerical gate executes real CUDA stage adapters and complete selected
training using a validation harness. The Hopfield numerical gate executes native
Viper workers. The final complete plans receive native preflight validation.
These checks do not constitute new independent Viper benchmark confirmations.
Published model pointers and historical benchmark receipts remain unchanged.

## Explicit scope

Frozen response-basis training, Interaction112 preparation, regulatory topology,
cell-pool construction, and historical control training remain external input
lineage. The new stages apply the retained response and control transforms and
verify exact replay. Main Family64 fitting uses all 6,757 modern annotation
columns with no CORUM source columns; the separate control branch is preserved.

Terminal training outputs include Viper resume state. Initial teacher
continuation actively consumes its checkpoint. Automatic arbitrary mid-run
resumption remains outside these entry points. The native publication commands
support candidate execution followed by independent benchmark confirmation.
