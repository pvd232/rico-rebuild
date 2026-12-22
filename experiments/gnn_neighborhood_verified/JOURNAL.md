> Historical record. The [conflict diagnostics amendment](README.md) supersedes the veto and alarm rules for the new C and D runs.

# Independent GNN placement journal

December 21, 2026 • Seed 123464 • Single NVIDIA L4 • HOLD outcomes sealed

## Accepted evidence

* VIPER run [01MADXK5W8PM4BYN2FCD7WHF6V](runs/initial/01MADXK5W8PM4BYN2FCD7WHF6V/resolved.yaml) measured **6,659 / 27,248** on the initial FIT projection. The [certified observation](runs/initial/01MADXK5W8PM4BYN2FCD7WHF6V/attempts/1/measurements/audit_fit.neighbor_agreement.jsonl) resolves to the same fraction as the independent Lean recount. [Input hashes](evidence/inputs.json) bind the ordering, prior, bank, response archive and fixed target probabilities. This is a projection diagnostic before training.
* [Reference parity](evidence/parity.json) compared a new fit against the pinned reference. The teacher completed 41 epochs. All 16 student streams, loss records and scheduled rates matched over 224 updates. Both adjusted and unadjusted predictions matched exactly across 82 × 5,000 entries each. The [prediction](evidence/reference.sha) and [checkpoint](evidence/states.sha) digests were verified again after transfer. These are direct runtime checks.
* [Masking tests](evidence/sentinel.json) changed packed seeds, dynamic proxy responses and both together. The six cases covered chunks of 64 and 37 with a common mask of 341. Candidate queries, logits and raw auxiliary gradients stayed identical. Changing visible inputs changed the bank. The visible candidate at index 0 passed independent self-exclusion probes. Swapping a hidden and visible candidate and changing the projection produced correct warm and cold behavior on the tested fixture.
* [Correction](evidence/correction.json) zeroed 168 FIT, 2 TUNE and 5 HOLD annotation rows after scaling. Other rows were unchanged. The worker checked the [arm sources](evidence/arms.sha). U began at 22:59:27 New York time. A continues from U only after its epoch-16 checkpoint and prediction replay.

## Investigations

The initial VIPER attempt [01MADX5XYXNDNS0S0XH07VVPMP](runs/initial/01MADX5XYXNDNS0S0XH07VVPMP/resolved.yaml) rejected a source change during verification. Its successor ran against a fixed source revision.

The first cache test compared checkpointed gradient-mode output with inference-mode output. A fresh comparison before any cache manipulation reproduced a maximum difference of 1.1920928955078125 × 10⁻⁷. The corrected test compares like modes separately and retains zero tolerance. Both restoration checks passed. The trainer, initial parameters and reference results stayed unchanged.

The GPU fixture passed dense versus gathered cross-entropy, candidate gradients, chunked backward, single-block veto, shared budget, cloned update, constraint, decoder gain boundary and cancellation tests.

## Limits

The reference, a pilot and any engineering pause cannot rank placements. No three-seed selection, relation-specific attribution or HOLD inference about performance is established. The active checks do not certify arbitrary CUDA behavior. See the [verification boundary](README.md#what-the-checks-establish) and [static reports](evidence/static).

## Pilot dispatch

The controller submitted [pilot.sh](pilot.sh) and started [watch.sh](watch.sh). The worker verifies the U and A outputs, then attempts B, C and D in order under the same worker lease. A failed gate or insufficient remaining time stops dispatch. Each completed fit has a separate digest receipt. A partial fit cannot enter model selection. The [collector](collect.sh) retains the prefix for gate review.

The first reference score attempt 01MADY9TXFQF4Q3EYJ9VRG09T0 failed at stage import. Both affected modules passed the isolated VIPER loader after switching their stage imports to absolute package paths. The retry reads the same verified prediction file.

## Certified reference score

VIPER run [01MADYM3C3MHZBBHD54XK749ZC](../gnn_verified_r_123464/runs/adjusted/01MADYM3C3MHZBBHD54XK749ZC/resolved.yaml) passed preflight and produced a [certified metric](../gnn_verified_r_123464/runs/adjusted/01MADYM3C3MHZBBHD54XK749ZC/attempts/1/measurements/score_tune.mean_pearson.jsonl). The [receipt](evidence/R.json) binds the prediction payload, aligned vectors, Lean checker and metric. The adjusted TUNE mean is 0.667903714360 for the first reference seed. All 82 integer witnesses passed Lean replay and a separate float64 cross-check. The rational result is exact for the truncated witnesses.

[Trace.lean](lean/Trace.lean) reads raw step logs, checks batch sizes, branch activation, hidden retrieval mass and pairing against U, and recomputes the strict suppression decision. Run it from the Lean directory with `lake env lean --run Trace.lean B <U-steps> <B-steps>`. A valid prefix establishes only a pilot decision. Full comparisons require a complete trial.

## First paired fits

U completed all 16 epochs. Its [224-row Lean replay](evidence/U-trace.json) checked the fixed batch schedule, branch inactivity and zero hidden retrieval mass. The 180-step continuation then completed from U, changing only step_weight. [The manifest](evidence/U.sha) binds both predictions, training checkpoints and diagnostic arrays. The controller verified every listed SHA-256 after copying the files. B began at 23:08:39 New York time.

The controller runs [certify-pilot.sh](certify-pilot.sh) in seed order. Each new evidence file is accepted only after the matching successful VIPER run has a certified observation for every claimed metric. Paired arm gates also require agreement with the independent Lean step-log replay. The source tree, VM lease and training schedule stay fixed. Accepted receipts are in [evidence](evidence). The presence of training data alone cannot admit a result.

## B feasibility

The worker passed the first five epochs with zero pre-graph vetoes in the 14 eligible epoch-five batches. The [independent Lean replay](evidence/B-pilot.json) read the [first 70 steps](evidence/B-pilot.sha), matched them to U and returned the same suppression count and pause decision. This is a pilot diagnostic. The full-run gate receipt and the performance comparison are separate checks.

## C feasibility · seed 123464

The new paired run started C at 23:17:27 ET on December 21 and paused at epoch five. [The saved 70-step prefix](evidence/C-pilot.json) matched the separately collected worker output byte for byte. Lean matched the paired schedule to U and counted 12 of 14 suppressed post-graph terms. The pause threshold is eight. The occupancy encoder triggered a conflict in eight batches, the region and cis encoders in five each, and the second graph layer in one. Counts overlap. D did not start. C has no epoch-16 score. The pause concerns the gradient rule and does not establish a performance ranking.
