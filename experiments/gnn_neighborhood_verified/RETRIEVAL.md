# E · Supervise production donor probabilities

This exploratory branch runs one new fit against the saved U control at seed 123464. The primary comparison is the difference in mean per-query Pearson correlation on all 82 TUNE rows at epoch 16. We use the reliability-adjusted predictions. HOLD labels remain sealed. E uses runtime checks and native scores without a Lean certification step. Earlier certification files in this directory describe the parent experiment.

## Intervention

Keep the same detached FIT teacher. Each query assigns probability to its 96 nearest other measured responses by cosine softmax at temperature 0.2. Keep the base retrieval mask, data, initialization, draw sequence, and 224-update schedule. From step 45, add mean cross-entropy on production retrieval weights. Use the existing 14-step ramp and gradient budget on the same encoder blocks. Record conflicts without changing coefficients. The learned retrieval matrix, temperature and prior ratio receive gradients through this loss. Their norms are logged separately and the encoder budget does not bound them.

The auxiliary query has clean identity features and the batch's masked graph. The production scorer sees the complete nonself bank of 1,702 detached FIT keys with live biological features. It applies the learned temperature times 0.975 once. This gives every teacher neighbor positive support. The scorer receives a zero placeholder for donor values. Base predictions still exclude all 341 hidden donors. The separate reliability adjustment applies downstream to residuals.

## Checks and interpretation

Check exact agreement with the explicit softmax at step 45. Replay the U comparison at epochs 5 and 16, checking initialization, target hashes, masks, draws, learning rates, and the pre-intervention trajectory. Inspect probability mass on the 96 nearest TUNE-to-FIT phenotypes, hits among the top 16, and mean total variation from U. These are diagnostics. A single paired seed cannot establish reproducibility.

Run from the repository root with the pinned private reference material, U evidence and an isolated worker receipt under inputs/gnn_retrieval. Run controller.sh from this directory via its repository-relative path. After collection run the project Python interpreter on compare_e.py from the repository root. Only summary statistics and checksums belong in Git.
