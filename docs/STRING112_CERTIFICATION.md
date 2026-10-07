# STRING112 certification

The frozen MIL choice is **all-treated OT + aligned control Family64 + STRING112**,
seed **123464**. Viper certification is deferred. No certification run has been
started or scheduled by this cleanup.

## Saved model

- [Model pointer](../models/direct_mil.json): checkpoint, prediction and numerical-source hashes.
- [Prepared inputs](../configs/inputs/mil.json): file hashes and locations.
- [Measurements](../experiments/string_interactions_20261006/results.json): select trial `string112`.
- [Training record](../experiments/string_interactions_20261006/records/string112/training.json): selected pass 6, completed passes 7.
- [Source settings and coverage](../experiments/string_interactions_20261006/graph/string.json): STRING v12.0, combined score ≥700, 112 PCA coordinates.

Saved TUNE is **0.662892055555348** and HOLD is **0.6245666905880851**.
These are direct development measurements, not independently confirmed results.
Hopfield retains its existing all-treated OT checkpoints and records.

## Remaining work

1. Confirm access to the existing numerical inputs on the persistent disk of
   `rico-source-l4-uswest4c`, zone `us-west4-c`, project `mantra-477901`.
   The experiment root is
   `/home/machina/rico-treated-qc-20261006/experiments/string_interactions_20261006/`.
2. Bind the prepared inputs to Viper run references with their original-download
   ancestry. The current input JSON lists files; it is not accepted directly by
   `load_model_inputs`, which requires native `RunArtifactDraft` references.
   Reuse completed OT, response geometry, Family64 and prior reconstruction.
3. Run the native MIL candidate with the saved training settings, compare its
   selected checkpoint predictions against the saved STRING112 arrays, then run
   independent benchmark confirmation. Save successful outputs before reporting.
4. Retain the benchmark specification under `benchmarks/` and its result beside
   the producing run under `experiments/`. Update the current pointer's
   verification status only after confirmation succeeds. Preserve the original
   direct measurements even if native execution differs.

The [publication command](../src/rico/commands/publish_mil_benchmark.py) owns the
native candidate and confirmation. The existing
[publication verifier](../tools/verify_mil_publication.py) assumes an older
reference-file layout and cloud index; adapt those inputs before invoking it.
This document records the remaining work and does not claim that the overnight
command is ready to run unchanged.
