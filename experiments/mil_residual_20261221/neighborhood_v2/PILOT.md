# The post-graph pilot hit the conflict threshold

**Seed 123464, adjusted TUNE Pearson, 82 queries.** The new neighborhood loss reached both graph layers and passed the hidden-response tests. In epoch 5 the safeguard rejected the entire auxiliary update in 12 of 14 batches. The protocol pauses expansion above seven. This is an incomplete placement comparison. HOLD outcomes remain sealed.

## What finished

| Recipe | Epoch | Adjusted TUNE | Difference from comparator |
|---|---:|---:|---:|
| R · rebuilt direct reference | 16 | 0.667904 | Exact replay |
| U · scaled empty profiles zeroed | 16 | 0.668988 | +0.001084 vs R |
| A · U plus 180 updates to W | 16 + 180 updates | 0.666204 | −0.002784 vs U |
| U · matched interim checkpoint | 5 | 0.662905 | Reference for C |
| C · post-graph neighborhood supervision | 5 | 0.662902 | −0.000003 vs U at epoch 5 |

The U gain occurred in 40 of 82 queries. Its descriptive paired 95% interval was −0.003558 to +0.006964. One seed provides limited evidence about a coverage fix. In U, zeroing graph injection at inference reduced epoch-16 TUNE from 0.668988 to 0.661075. That shows the fitted model uses the graph. It does not identify the responsible relations.

A reproduced U exactly at update zero and changed only W. Its FIT neighborhood cross-entropy fell from 9.2867 to 7.0129 and top-16 overlap with the target top 96 grew from 26.05% to 48.81%. TUNE declined even as FIT neighborhoods improved.

[Paired pilot data](evidence/pilot.json) · [U epoch history](evidence/U-epochs.jsonl) · [A trajectory](evidence/A-history.json) · [C epoch history](evidence/C-epochs.jsonl)

## Why C stopped

All 44 base steps matched U on masks, query noise, loss and parameter changes. The first gradient and optimizer update matched exactly. Teacher keys and cell draws matched through epoch 5. No hidden donor received weight. No step clipped. Step 45 used 15.39 GiB and took 5.40 seconds. The post loss ran on all 1,703 candidates. It contributed on five of 26 offered batches through epoch 5.

The original rule applied a veto to the whole auxiliary if any monitored block had cosine below −0.5 with the response gradient. During epoch 5, 11 of the 12 vetoes came exclusively from the region, occupancy or cis encoders. The occupancy encoder alone crossed the threshold in eight batches. Its median response-gradient norm was 0.00000320. Every vetoed batch had a positive cosine when the gradients were concatenated across all monitored blocks. This is why a working differentiable graph could still receive almost no additional training signal.

[Gate record](evidence/gate.txt) · [Per-step gradients](evidence/C-steps.jsonl) · [Conflicts by block](evidence/conflicts.json) · [Fixed-weight calculation](evidence/veto_audit.json)

## One proposed revision

Keep the same loss, original pre-veto coefficient, per-block caps, ramp, masks and base gradients. When a block conflicts, remove only its auxiliary gradient. Keep the other auxiliary gradients at their original scale. Never redistribute the removed contribution.

Recomputing that rule at the 14 logged epoch-5 states would leave some auxiliary gradient in every batch and both graph layers in 13 of 14. The mean ratio of the weighted auxiliary norm to the response norm across monitored parameters rises from 1.15% to 11.34%. This calculation holds parameters fixed. It gives no new TUNE prediction. Reproduce it with `python -m placement.conflict evidence/C-steps.jsonl`.

This revision changes the optimization rule. A new paired pilot would have to start at initialization. The recorded C run ended at epoch 5. Its stored bundle includes inputs, initial weights, teacher state, step records and interim predictions. There is no resumable epoch-5 student checkpoint. B, D, extra seeds and HOLD scoring were left pending under the stopping rule. The next comparison must keep the same stop threshold and explicitly count partial and complete vetoes separately.

## Provenance

[U and A receipt](evidence/placement_u_123464.receipt) · [C pilot receipt](evidence/placement_c_123464.receipt) · [Validation receipt](evidence/placement_validation_1221.receipt) · [U bundle](evidence/U-object.json) · [C bundle](evidence/C-pilot-object.json)

Each cloud bundle was read back by generation and checked against its local SHA-256. The source and gate receipts are linked in the [implementation notes](README.md). The pilot had a separate process monitor to pause the worker at the gate. The paired launcher now terminates the whole fit process group if validation fails. A local process fixture checked the passing and failing exits.
