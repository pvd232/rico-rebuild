# Explicit implementation review: Interaction112 real versus zero

Performed after the first implementation pass, before training. Reviewer: implementing agent; this is a self-review, not an independent review.

| Reviewed issue | Implementation / required evidence |
|---|---|
| The add-back would otherwise also enlarge the model relative to its control. | Both arms use input288 and metric416; all trainable shapes and counts match. |
| Identical RNG seeds alone would not match decoder initialization, because calibration depends on input predictions. | Force a zero bypass during initialization and calibration in both arms; require exact complete initial-state hash equality in the CUDA gate and training reports. Enable the real bypass only afterward. |
| Appending112 could accidentally expand the graph itself or project biological states through a smaller bottleneck. | Keep biological propagation176, its response projection176-to64 and masked response width64. Expand only the query input and retrieval descriptor. |
| Noise scale formerly followed the entire feature vector. | Compute noise scale before concatenation from G176 only; objective noise width remains176, leaving112 unchanged. Gate asserts noise shape and exact descriptor values. |
| The cached interaction coordinates have a historical scale convention. | Use existing prepared112 values; divide the appended input-weight columns by recorded interaction_scalar identically in both arms. Keep the current unified joint descriptor normalization and no learned balancing ratio. This is documented explicitly. |
| A zero arm must not depend on the numerical values of the withheld descriptor. | Construct zero112 with zeros_like; require exact prediction invariance to NaN-poisoned stored Interaction112 in the zero arm. |
| Supervised Family64 could return through an old path. | Require exact prediction invariance to poisoned state.family and prepared identity[:,:64] in both arms. Teacher/control remain deliberately unchanged. |
| Descriptor may reach only query or only retrieval. | Independently check that real-versus-zero descriptor changes query and retrieval embeddings; require nonzero appended input-weight gradients in the real arm and zero in control. |
| Shared biological graph could leak hidden donor responses. | Repeat exact hidden-response poison invariance; preserve query and donor masking. |
| Checkpoint metadata could lose the arm switch. | Serialize Architecture.interaction_bypass and strictly reconstruct/reload each arm; require exact prediction replay. |

Bounded CUDA gate also checks all graph gradients, full128-query objective/backward, optimizer coverage, fixed decoder basis, and exact full initial-state equality across arms. A gate failure blocks training. No model is warm-started from prior selected checkpoints. Both arms reuse immutable prepared inputs and frozen biological sources; scores precede deferred artifact publication.

Pending: CUDA results, recorded training initialization equality, and post-run selected-checkpoint review.
