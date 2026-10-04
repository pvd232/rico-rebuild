# Teacher checkpoint confound: implementation audit and bounded tuning

The frozen teacher behind the Family64 arm (canonical HOLD0.588776315) is the epoch25 model from targeted audit run36146908076. Its archived teacher_metadata.json and teacher.pt both record best_epoch25. The full restored-population rebuild instead forced teacher epoch40, while sweeping **student** duration. Consequently the observed -0.002382262 conditional HOLD change confounds new teacher inputs/weights with teacher checkpoint duration. It is not an isolated population-effect estimate.

## Audit

Pin and verify the original teacher metadata and model. Reuse the already verified rebuilt response210 basis, target values, Family64 and response64 cell bags from run36296604190. Execute the original `direct_mil_1500_clean_recovery.teacher_bank` function directly. A subclass observes `train`/`eval` transitions and saves epoch10/15/25/40 checkpoints; it changes no module, parameter, objective, optimizer or training batch.

Require exact equality between this original function's epoch40 parameters/keys and the preceding rebuilt teacher, plus identical FIT-LOO history. An audit mismatch stops the student panel. The original function's internally FIT-selected return is recorded only as a diagnostic and is not used to select this panel's teacher.

## Five variants, three student seeds

- Old teacher epoch25 + rebuilt Family64, responses, donor values and newly trained student: confirm the 0.588776315 canonical reference across seeds123460/123461/123462.
- Rebuilt teacher epoch10.
- Rebuilt teacher epoch15.
- Rebuilt teacher epoch25: matched-duration comparison.
- Rebuilt teacher epoch40: previous full-rebuild reference.

Every student uses the same deterministic initialization policy, 16 epochs, coefficient/identity objective, T=.20, family weight4, 1427 donors, PPI112, and unchanged control state/shift path. Epoch40 student checkpoints and the existing canonical old-teacher reference are reused with byte-parity checks; only missing arms are trained.

Select the overall variant and the best fully rebuilt teacher independently using mean TUNE PearsonDelta across the three seeds. No HOLD selection; no FIT+TUNE refit. Freeze every prediction and the complete ranking before opening new-arm HOLD truth. Report every HOLD result, paired-seed gains, original-truth HOLD, coefficient correlations, separate loss terms and identity/retrieval diagnostics. TUNE privileged teacher alignment remains unavailable.

All numerical execution is confined to Actions on mantra-rico-l4-regular-2, with a 15-minute job limit. Reuse completed artifacts; no atlas download, control refit, new response basis, descriptor recipe, or broad hyperparameter sweep. Verify every saved prediction and all teacher keys in a fresh process, then publish the verified files to ViperCloud.
