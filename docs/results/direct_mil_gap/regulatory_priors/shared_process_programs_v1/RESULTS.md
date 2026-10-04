# Shared process programs: positive short continuation

**The new learned process-to-expression route improves this controlled short test.** It beats the continued heterogeneous baseline and the membership-rewired control on both TUNE and HOLD. Disabling the trained program removes the gain. The improvement is modest in absolute score; this is evidence that the added biological sharing can help, not a completed full retraining or a causal validation of inferred gene effects.

[Successful independent checkpoint replay and statistics](https://github.com/pvd232/rico-rebuild/actions/runs/36780720502) · [Training run](https://github.com/pvd232/rico-rebuild/actions/runs/36780362934) · [Protocol](PROTOCOL.md) · [Raw results](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_process_programs_v1/program_probe.json) · [Checkpoint and artifact receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/shared_process_programs_v1/github_receipt.json)

## What ran and what changed

The existing heterogeneous backbone, AG region/occupancy/cis context route, directed activity graph and 13 annotated terminal channels all remain. The added route reads process states before they are forced through known terminal target edges. It learns a shared expression map through two matrices, U and V, and feeds that gene-shaped field into the same nonlinear decoder as the existing response factors and activity channels. The backbone and both new maps optimize jointly. No backbone is frozen, and no baseline-error target is fitted.

The 14,284 named process states are pooled into 2,981 existing FIT-support groups. Their activities are normalized per query, then mapped through 128 shared response programs to all 5,000 output genes. Existing component and reaction semantics govern activity propagation. Unknown process-to-expression associations can now be learned without a curated terminal edge. This does not make each learned association an established causal mechanism.

AG remains trainable in the heterogeneous context route; compiled AG terminal links remain in the old mechanism route. This isolated experiment does not add dynamic conditioning of mechanism transitions by learned AG embeddings. Existing teacher alignment stays at one.

U and V are initialized from direct FIT response targets, then jointly trained for six minibatches. This supervised initialization is part of training. It is not a response-independent prior and does not use TUNE/HOLD outcomes. Existing predictor weights and Adam history come from the verified epoch-16 checkpoints; this is explicitly a diagnostic continuation.

## Fixed six-update endpoint

| Arm | TUNE | HOLD |
|---|---:|---:|
| Continued heterogeneous baseline | 0.662177406 | 0.619274602 |
| Continued existing unified model, no new programs | 0.662478828 | 0.619215755 |
| **Correct process programs** | **0.663589919** | **0.620002092** |
| Degree-matched rewired program memberships | 0.661937150 | 0.618654704 |
| Correct-program checkpoint, new program disabled | 0.662473487 | 0.619210056 |

The correct programs exceed the historical HOLD reference of 0.618852720 by 0.001149372. The more relevant comparison is the identically continued heterogeneous baseline: +0.000727490 HOLD and +0.001412513 TUNE. The real-minus-rewired difference is +0.001347388 HOLD and +0.001652769 TUNE.

Conditional paired identity-bootstrap 95% intervals on HOLD are:

- Real minus continued heterogeneous baseline: +0.000727490, interval [0.000167294, 0.001291818].
- Real minus continued unified terminal control: +0.000786337, interval [0.000230968, 0.001352788].
- Real minus rewired programs: +0.001347388, interval [0.000591401, 0.002139193].

These intervals resample identities for one seed and fitted checkpoint. They do not establish reproducibility across training seeds or constitute an untouched paper holdout result. HOLD remains development evidence.

## Why this is more informative than the earlier near-tie

Removing the correct program from its trained checkpoint lowers HOLD from 0.620002092 to 0.619210056, close to the continued terminal control. Thus the improvement is directly associated with the new program input rather than only a global change in the shared backbone.

Both new-program arms start with exactly 5% FIT-reference prediction influence and the same coverage. Rewiring preserves role- and split-specific perturbation and process degrees, per-query seed weights, and zero coverage. It changes roughly 69–98% of edges across nonempty role/split strata. The original AG and terminal routes remain correct in both arms. Weighted process totals are not preserved; this control specifically tests the new program's biological assignment, not all biological priors in the model.

The new field is nonzero for 1,405/1,703 FIT, 77/82 TUNE and 243/272 HOLD perturbations. Independent checkpoint replay verifies the real and rewired coverage masks are exactly equal, not merely their counts. These are the new field's coverage counts, not the union of all old and new routes.

The new route remains numerically substantial after training: correct-program prediction RMS is 5.59% of the fixed FIT reference on the sampled FIT queries, 6.10% on TUNE and 5.96% on HOLD. Its maximum per-query effect is about 6.87%, below the conservative 25% bound. The old mechanism retains its own separate bound.

## What training did—and did not—establish

Before the six joint updates, the supervised real-program initialization already scores TUNE 0.662854954 and HOLD 0.619875379. Afterward those become 0.663589919 and 0.620002092. Most of the HOLD improvement therefore comes from opening and FIT-initializing the new readout; six joint updates show the gain survives initial coadaptation. They do not establish long-run stability.

The sampled FIT score rises from 0.426484 to 0.429766 in the real-program arm, while rewired rises from 0.423974 to 0.427926. These FIT scores are in-sample for the all-FIT supervised program initializer. The rewired arm's improved FIT score alongside worse HOLD is another reason not to infer generalization from training fit.

At the first actual prediction-loss diagnostic, the real program has nonzero gradients into U (norm 0.006537), V (0.000802), and its signed gain. The gain derivative is -0.00045065: local gradient descent favors increasing the useful field. The rewired gain derivative is much smaller (-0.00000396). This attributes first-step pressure on the added field; it does not identify the source of every historical training failure.

## Compression is not yet fully validated

The FIT-only capacity check uses a fixed 80/20 identity split, untrained activity parameters, and a response basis fitted only inside the training portion. The uncompressed grouped-state ridge scores 0.263537 validation Pearson. Rank 128 scores 0.274827, but its predictions differ from that uncompressed map by 15.17% relative RMS. Ranks 16 and 64 differ by 27.57% and 18.26%.

Thus the 128-program approximation preserves—and improves—this validation correlation metric, but **fails the prespecified 10% prediction-reconstruction check**. The protocol's declared fallback to 128 was used; no TUNE/HOLD result chose that rank. We have not established that compression preserves all useful information or that the inherited process grouping is optimal. A wider or uncompressed FIT-only comparison remains necessary before treating capacity as settled.

## Runtime, validation and receipts

All four arms receive the same six 128-query minibatches, hiding masks and RNG streams, with full FIT reconstruction each step. Their training-stream hashes match. Training data, active model parameters and activity buffers remain on CUDA; graph-edge operations and U/V contractions are vectorized. Twelve tests pass, including old-route parity, added target reach, shared gradients, bounded influence and Adam-state preservation.

The four training loops total **45.53 seconds**. Correct and rewired program steps average **2.22–2.23 seconds** each, versus 1.92 seconds for the existing unified control and 1.22 seconds for its smaller heterogeneous baseline. The new program increases the unified step cost by about 16%. The largest gradient norm is 0.2421 across the program arms, with zero clipping and no nonfinite stops. Setup, FIT initialization, evaluation, checkpoint writes and independent replay take additional time. No training-peak-memory number was saved before the export error; the replay's memory value must not be represented as the training peak.

The training job appears red because its final confidence-interval export mixed float64 scores with float32 quantile levels, after all arms and checkpoint replays completed. The successful finalizer reloads all four checkpoint files, verifies hashes and exact score replay, produces paired intervals and coverage checks, and performs **zero training updates**. Earlier preflight failures and their corrections are recorded in the receipt.

Code: [program module](https://github.com/pvd232/rico-rebuild/blob/5b643e163a33c9634533da039b6fa8d9d2cc1a52/src/rico/domain/shared_process_programs.py), [training runner](https://github.com/pvd232/rico-rebuild/blob/5b643e163a33c9634533da039b6fa8d9d2cc1a52/tools/probe_shared_process_programs.py), [successful finalizer](https://github.com/pvd232/rico-rebuild/blob/936681e1fc295cefc114943ace92688aae47966f/tools/finalize_shared_process_programs.py).

## Decision supported by this test

Retain this architecture as the candidate: it now learns a useful shared downstream signal while preserving AG and the existing backbone. Do not return to a silent residual branch or claim that restoring the old terminal-gain arrangement solves the missing-readout problem.

The next scientific check is a capacity comparison confined to FIT, followed by one fixed-budget matched training test from fresh predictor initialization. That test must retain correct-versus-rewired controls and record the full training curve. A separate full upstream rebuild is still required for the final end-to-end pipeline claim. This short result supports pursuing that test; it does not replace it.
