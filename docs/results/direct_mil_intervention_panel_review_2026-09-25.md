# Intervention panel and workflow review

Verdict: **Approve** the inspected harness/workflow for the bounded experiment, subject to passing the declared CPU/CUDA gates. The separate model review finding is closed on model SHA-256 `cf7c639c1986459c88360c0529227675b1d352403b1fe76ecd440ea7042c5091`. This is not approval of a trained model or of any scientific conclusion.

Reviewed new-file snapshots, all lines:

- `direct_mil_intervention_panel.py`: SHA-256 `918eabc963328cb102f44577e1bccec3e8805561c8160c07c57a9eb179fbc9bc`, 389 lines. All 340 original lines and the 49-line diagnostic addition/call change were reviewed.
- `.github/workflows/direct-mil-intervention-panel.yml`: SHA-256 `9ee24fdf6a4c484e5da843ed0c2addba4dfbcbdc05b21923caaa1e719bfe477f`, 48 lines.

Review mode is independent under the requested `code-review` skill. The frozen sparse-heterogeneous, Control64 and full-AG loaders, retrieval scorer, feature/statistics helper, and original recovery code were inspected as interfaces; their bytes are not changed by this harness. The new model has a separate review receipt. Exact checkpoints/results do not yet exist.

## Invariants and counterexamples examined

- Paired arms must begin at identical weights: both reset the same seed, and the second initialization must match a digest over every first-arm state tensor. Configuration fixes one seed, 32 full-FIT optimizer steps and the same checkpoint candidates. This is explicitly not historical minibatch-budget parity.
- Donors and queries must use the same current encoder: prediction encodes every node once with the selected arm, and selects FIT donor rows from that same identity tensor. Training delegates to the model's exact gradient-cache step. A shuffled global graph order cannot silently substitute FIT-local labels: graph indices are validated by the frozen loader, while retrieval diagonal masking uses local `0..n_fit-1` indices.
- Control and response arrays must retain their provenance and split identities: the frozen loader validates source/input hashes, axis labels and predicted Control64. FIT global-PD uses the existing correction fitted on FIT labels, evaluated at predicted FIT controls, with an explicit in-sample correction caveat. `global_delta_fit` is an existing scoring member used by the pinned original recovery implementation at its lines 625–627.
- TUNE alone selects checkpoints: per-arm candidates are steps 8/16/32, ties prefer the earliest; the arm tie prefers late. The selection receipt is saved before materializing HOLD truth. Saved HOLD predictions before selection do not read HOLD labels. HOLD is identified as a previously observed development split.
- Functional interventions must change both query and donor representations: every AG permutation, intervention-message lesion and all-graph lesion calls the complete prediction path again. AG masks are permuted with their feature rows. Controls and topology retain gene identity. The early message-off lesion leaves local normalization active; late-arm results must remain exactly identical under this lesion.
- Retrieval changes must be distinguished from response changes: the diagnostic records donor-weight L1 change, coefficient L2 change, gene prediction RMS, identity/query differences and score changes. No assertion equates changed donor weights with useful predictions.
- Selected-checkpoint mechanism diagnostics use the 16 smallest graph indices in each of FIT and TUNE, with no outcome-dependent sampling. Directed breadth-first reachability uses the union of typed edges in their correct source-to-destination orientation. Layerwise signal RMS and active fractions distinguish target, non-target, hop and unreached groups. Separate teacher and response gradients are taken with respect to all FIT identity outputs, including donor roles, and are explicitly not described as encoder-parameter gradient agreement.
- Replay must bind the selected weights and predictions to input/source identities: checkpoint metadata binds model configuration, initial state and source/input hashes; replay verifies every manifest input/output digest, reconstructs saved FIT AG normalization, reloads selected states strictly, and compares all saved numeric prediction fields and perturbation labels across FIT/TUNE/HOLD with tolerance `1e-5`.
- The workflow must run on the intended compute and preserve failure evidence: dedicated self-hosted label and hostname assertion require `mantra-rico-l4-regular-2`; checkout uses the workflow's exact Git SHA. CPU and CUDA model tests precede training, fresh-process replay precedes publication, and JSON artifacts are uploaded even after failure. Total job timeout is 40 minutes. First-step duration and peak CUDA allocation are recorded, then every optimizer step is logged.

## Findings

No actionable correctness finding in these two snapshots. The separate model objective-parity finding was repaired and reviewed; its focused CPU observer passed.

## Evidence, exclusions and residual risk

Full source inspection is complete. The reviewer independently ran `py_compile` successfully on the final harness and model and inspected callers/callees and static interfaces. Real GPU workload memory/runtime, sparse CUDA backward, paired scores and checkpoint replay remain execution gates, not established facts.

The fresh process replays the two selected unlesioned checkpoints. Functional lesion prediction artifacts are hash-protected but are not recomputed by `--verify`; do not claim independent lesion replay. Performance uncertainty is a paired perturbation bootstrap conditional on one seed and selected checkpoints, explicitly not seed or selection uncertainty.

Intervention spread is sampled on 32 perturbations, not exhaustively measured on all targets. Teacher-versus-response agreement is measured at the identity output, not after projection into shared encoder-parameter gradients. These distinctions limit claims about objective conflict or universal propagation behavior. Any later addition changes the reviewed candidate and needs a bounded follow-up review.

The fixed response memory, teacher, correction and response basis remain frozen. This review establishes no benefit, causal correctness, model promotion, or support for a sequence-specific effect before the experiment's results are available.
