# AdaPert frozen alignment-gradient sprint — self-review

Base: ce8da070887886b1aef596ce82be680a7c233499. Scope: alignment_gradient_probe.py, its focused fixtures, and adapert-alignment-gradient-sprint.yml. This is a bounded code self-review, not independent certification or recovery of author code.

Question: on a response-independent sample of 256 treated FIT cells, do the saved GAT checkpoints preserve response diversity through the trainable response projection, and do the weighted non-DEG/alignment terms send material gradients to the graph/selector relative to reconstruction? No optimizer step, state-buffer update, validation/test evaluation, checkpoint selection, or architecture change is permitted.

The sample is chosen solely from treated-row indices and perturbation IDs with seed 424242; exact row IDs are persisted before response inspection. Both checkpoints use the same rows and fixed Gumbel tensor (seed 20260926). BatchNorm/dropout remain in eval mode, making gradient measurements conditional diagnostics rather than reconstruction of the historical training trajectory.

Loss terms reproduce the current source definitions. Gene-mean reconstruction is reported only as the exact 1/5000 arithmetic rescaling of the reconstruction gradient; it is not used to update weights. Gradients use autograd.grad, so parameter grad buffers are not written. Group norms cover structural, selector, predictor, and response-projection parameters.

Correct-versus-cyclically-permuted target alignment and raw/projected/context stable-rank geometry distinguish target collapse from context collapse. All model parameters and buffers must equal their pre-probe bytes after measurement; checkpoint SHA256 must remain unchanged; no validation or TEST path exists in the probe.

Shared GPU lock and process guard prevent concurrent work. The workflow is capped at ten minutes with an eight-minute probe timeout. Focused fixtures cover response-independent control exclusion in sampling, collapse-sensitive geometry, and parameter-group classification. Mechanical checks and candidate-diff inspection determine the final verdict.

## Completed prelaunch review

Reviewed the entire prepared diagnostic, fixture file and workflow against the current loss, parent loader and fixed-data builder. Repaired a CPU DEG-table/CUDA-index mismatch before launch. Repaired group-gradient cosine normalization: coordinates absent from one term must still contribute to the other term's norm; a disjoint-coordinate fixture now catches the previous error. Added equality against the actual model loss and an assertion that autograd.grad leaves parameter gradient buffers untouched. A zero-response projection comparison tests the target head's constant component without changing training. The conditional probe uses one 256-row batch with evaluation-mode normalization; it does not claim to recreate historical minibatch training.

Mechanical evidence: 4 focused CPU tests passed, critical-error/import lint passed, files formatted. Full L4 probe and parameter/buffer immutability remain runtime gates. Verdict: approved for this bounded frozen-weight diagnostic, not a claim of a faithful author implementation or predictive improvement. Previously prepared task files were retained and repaired rather than discarded. No other project files changed.
