# AdaPert publisher reproduction — 2026-12-27–28

## Protocol

Fresh seed-1 training of the released AdaPert code at `2c52f27d5c4a03f679b203963bdbe1a8fe9d016d`, with the publisher's K562 data, configuration, GenePT embeddings, and TxPert split pinned and verified. FIT contains 733 perturbations and the non-targeting condition; TUNE contains 82 and HOLD 272 perturbations. Evaluation uses the publisher's 5,000-gene panel and 38,475 held-out treated cells. The released training configuration validates every two epochs, with a 200-epoch cap and patience of 25 validation checks.

A 12-hour Spot L4 lease bounded the run. Training received SIGTERM at 2026-12-28 10:36:16 UTC after 122 completed epochs and exited normally. The configured early-stopping patience had not expired; this is a **lease-limited reproduction**, not a fully converged or completed training run. The selected checkpoint is the earliest maximum validation score, epoch 92 (zero-based 91), step 160632; HOLD was not used for selection. The publisher's unmodified prediction and full CellEval scripts completed afterward.

## Results

| Metric | Pearson-Δ |
|---|---:|
| TUNE, training evaluator | 0.6557958445330037 |
| HOLD, training evaluator | 0.6190716416612678 |
| HOLD, publisher CellEval | 0.619987205525189 |
| HOLD, independent recomputation | 0.6199869673516545 |

The independent calculation uses the publisher predictions and global-control-centered per-perturbation mean profiles, not independent model inference. Maximum per-perturbation Pearson discrepancy versus CellEval is 4.483 × 10⁻⁶; all 272 held-out perturbations and the 5,000-gene axis were verified. This run reproduces the published score approximately, despite the lease cutoff. The training-time and standalone evaluators are distinct. Comparisons with RICO should retain the distinction between evaluation protocols and response construction.

## VIPER evidence

Native diagnostic run `01MAY54A8YQHTSDMBEEPJS1TZ2` verified and exported as a portable evidence bundle with manifest SHA-256 `a34caf25f21f79e64ea604c48c067eef764f50e6cfcdb4a16b4dd63b78fbca83`. The recovered metrics are cited by their exact native content digests in `metrics.json`. The original checkpoint, predictions, official evaluator outputs, compact independent evidence, runtime lock, and portable bundle are retained in the authorized remote experiment archive, not checked into Git.

The full-training evidence check correctly rejected this incomplete patience schedule. The lease-limited check-in instead validates the recorded cutoff and actual successful evaluation, preserving the incomplete training status. Its source snapshot is `4140fccd73b3a8228cc0854a48ad5f4803efdee9`, also retained with the experiment. The three metrics resolve to the exact reported values.
