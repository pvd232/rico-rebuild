# Paired continuous-gradient pilot

**C finished all 224 updates. Keep U as the control.** Continuous weighting cleared the suppression gate. The fixed epoch-16 adjusted TUNE mean was lower by 0.000010498. This is a single paired seed, with 82 queries and 5,000 responses per query. It gives no evidence of a meaningful improvement. The three-seed placement decision remains open and HOLD outcomes remain sealed.

| Adjusted TUNE Pearson | U control | C continuous | C minus U |
| --- | ---: | ---: | ---: |
| Interim epoch 5 | 0.662905002 | 0.662891566 | −0.000013436 |
| Fixed epoch 16 | 0.668987964 | 0.668977466 | −0.000010498 |

C scored higher on 43 queries and lower on 39. U and C matched on the first 44 logged base-only steps. All 180 eligible steps delivered post-graph supervision. Of 2,160 block coefficients, 45 were reduced and zero were suppressed. The reductions occurred in the occupancy, cis and region encoders. Both graph layers retained the offered coefficient throughout.

At epoch 5, fully suppressed batches fell from 12 of 14 in the [original pilot](PILOT.md) to zero. Four batches had a partial reduction. The mean ratio of weighted auxiliary norm to reference norm was **11.38014%** for epoch 5 and **12.67796%** for all eligible steps. The earlier 11.34947% estimate used the old trajectory. The trained model visited different parameter states. Neither paired arm triggered clipping or a collapse alarm.

## Verification

The [epoch-5 receipt](continuous_audit/prefix/receipt.json) identifies VIPER run `01MAE19PTTSWFT1ET0D74SV6ZZ`. The [final receipt](continuous_audit/full/receipt.json) identifies run `01MAE1YWNAWR480PR5ZPRK955A`. VIPER certified nine interim and fourteen final metric results. The paired difference cites both score results. All 406 recorded optimizer counters matched the expected schedule. These are checks on stored observations and execution evidence. They leave the CUDA kernels and the FP32 logging path outside the formal proof.

- [Exact values and per-query witnesses](continuous_audit/full/report.json)
- [Certified metric records](continuous_audit/full/measurements.jsonl)
- [Lean coefficient proofs for all 180 updates](continuous_audit/full/Coefficients.lean)
- [Checkpoint archive](continuous_audit/full/C-continuous-object.json) and [worker file hashes](continuous_audit/full/worker.sha)
- [Audit scope, assumptions and reproduction](continuous_audit/README.md)

## Fixed protocol

This amendment applies only to the post-graph C pilot at seed 123464. All original arms retain their legacy defaults. Reuse the pinned 16-epoch U control, restore the reference and rerun masking checks. Train C from initialization. Require equal labels and row order for TUNE scoring, identical initial parameters, teacher draws, masks, learning rates and RNG streams, and exact agreement of the first 44 base-only updates. Fix the endpoint at epoch 16. HOLD outcomes remain sealed. No model selection is possible from this pair.

Use the [proved budget](optimal_mass/README.md). Preserve the original scalar offer, 14-step ramp and cap. Choose the largest representable nonnegative binary32 coefficient per block satisfying the 25% norm limit and the 7/8 reference floor on recorded summaries. Keep the original base backward pass. Add detached post-graph contributions before clipping. A block-dependent update has no single weighted loss, so total is the base loss and the raw post loss is logged separately.

On each live step, check elementwise numerical equality of each affected gradient to the base plus the rounded contribution before clipping. Record the reference squared norm, contribution squared norm and inner product from double-precision reductions. Reject an observed excess above relative tolerance 0.00001 in either budget check. Preserve existing clipping, optimizer and constraints. Record actual parameter displacement by block. Treat partial reduction separately from a fully suppressed step. Retain the original epoch-five gate of more than seven fully suppressed batches and the existing collapse and clipping alarms.

The [worker manifest](evidence/continuous-source.sha) binds the staging inputs and code. Run bootstrap.sh on the pinned private L4 with the original worker package, then continuous.sh with the instance ID. Each entry point requires an isolated directory. The reference and U archives are read by generation and digest. A failed gate prevents acceptance. The supervised comparison is the difference of mean per-query adjusted Pearson correlations on the same 82 TUNE rows. The first seed is descriptive only.
