# Unified model: fresh-training acceptance

The preserved-mechanism warm start is a temporary diagnostic. Its checkpoint and scores establish transfer behavior and help isolate integration problems. They do not establish that the unified architecture can be trained successfully from its inputs.

The final model must be freshly initialized and trained through a reproducible GitHub Actions entry point. It must learn the heterogeneous backbone, AG encoders/message transformations, process/activity parameters and shared decoder jointly on FIT under the declared prediction objective and auxiliary-loss recipe. The successful heterogeneous checkpoint remains an evaluation reference. Transplanting its weights, combining independently trained module checkpoints, or replaying cached predictions does not satisfy this fresh-training requirement.

The signed activity architecture, bounded scale calibration, full AG/prior inputs and controls developed in the diagnostics are retained as design decisions. Their parameter values are learned again in the final training run. Keeping the diagnostic checkpoints for comparisons is compatible with this requirement; their learned weights are not the initialization for the accepted fresh run.

The input manifest must identify expression inputs, perturbation splits, canonical gene mappings, assay tracks and prior records, with hashes and rebuild commands. Derived FIT inputs such as normalization, the response basis, donor memory and teacher supervision require explicit construction or training stages and lineage. Source-data and prior caches are storage conveniences. Any reused learned upstream artifact must have a declared training stage and split provenance; the pipeline must support rebuilding it from the declared inputs. Saved evaluation predictions cannot replace a model forward pass.

Acceptance evidence must include:

- A fixed code revision, input manifest, initialization seed/hash, training recipe, optimizer and update counts. The fresh predictor's initial state must come from its initializer and declared inputs, without loading a prior trained predictor checkpoint.
- All intended trainable components in the joint optimizer, finite gradients, measurable activity influence, the agreed gain bounds, GPU-resident execution and vectorized graph operations.
- Matched heterogeneous-baseline, real-prior and shuffled-prior training under the same split and budget, with coverage and scale matched for the null. FIT determines preprocessing and calibration. TUNE/HOLD results are reported for every arm; HOLD remains development evidence after the existing repeated inspection.
- A saved newly trained checkpoint, strict reload, actual inference from inputs, score replay, and GitHub-linked provenance. A checkpoint-only intervention or warm-start continuation must be labeled as such and cannot satisfy the fresh-training claim.

Status: **required, not yet completed for the current signed-activity architecture**. The immediate integration work can continue using short checkpoint diagnostics, but final acceptance requires the fresh matched training run above.
