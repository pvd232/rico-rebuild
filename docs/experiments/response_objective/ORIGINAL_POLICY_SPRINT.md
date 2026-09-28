# Frozen Hopfield original-split policy sprint

Parent: 13bd59cdade0978dff9105ce6a91c83d14e69e45. Receipt SHA256:
6c0520e2fc1f25f8cf7b0115551ca9713d8fe4943c2ee29d79e3d57018e2345f.

Replay original and expanded presets using saved transforms and policies, including
cloud artifact authentication and prediction comparisons. Local MPS replay must have test PD drift at most 2e-6
from the frozen L4 results; recorded prediction drift is reported explicitly. No retraining,
preprocessing fit, loss recalibration or checkpoint reselection.

The original split has 1,427 FIT, 357 TUNE and 273 HOLD perturbations.
Freeze a 42-point inference grid before execution: temperature 0.045, 0.050,
0.0525, 0.055, 0.0575, 0.060, 0.065; top-k 400, 600, 800, 960, 1200,
1427. Include the original per-seed policies as a tie-preferred control.
Gene-shift scale stays 1.0. Use all three recorded seeds.

Select one shared policy by mean TUNE PD across seeds. Separately evaluate
equal-weight three-seed ensembles and select their shared policy by ensemble TUNE
PD. Freeze both selections before evaluating new HOLD predictions. Report mean
single-seed performance and ensemble performance separately. Known baseline test
scores and historical test exposure are acknowledged; this is development work,
not an untouched external evaluation.

Code review: no bind() or SVD call; observed-effect keys are reconstructed by applying the saved metric map,
projection, mean and scale. These transforms are never fitted again.
The data, transforms, policies and checkpoint loss weights must match the parent.
Expanded artifacts are authenticated and replayed in their own split only.
The only optimization criterion is the existing float64 TUNE Pearson evaluator.
Every selected matrix is replayed exactly in a second process and published.

Execution: user-authorized local MPS. No gradient updates. A close gain should
be confirmed on the original L4 before claiming exact equivalence to its receipt.
