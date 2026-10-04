# Predictable process-program initialization: fixed protocol

Frozen before new outcomes. Rank 128; direct process memberships; no routing.

## Hypothesis

The existing initializer selects the largest uncentered response-energy directions. Some may be poorly predictable from grouped process memberships. Selecting the same 128 gene directions jointly with ridge regression could improve identity-held-out FIT prediction and provide a better initialization for joint training.

## Initial screen

- Existing graph `bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5`; canonical FIT truth `189cfff0e4726e146545416f485daf3f7f51ab719c1e66bdfdd22d963f10790b`.
- Untrained `MechanismActivity` defaults, `ProcessPrograms.program_depth=0`, existing process groups and row normalization. No response-trained checkpoint, teacher, donor memory, control shift, or cached gene basis. Graph grouping is response-free and fixed; held-out membership covariates can influence this existing grouping.
- Three fixed identity-held-out FIT folds, CUDA permutation seed 881791. Rebuild every response-derived basis and coefficient from each outer training fold only. All 5,000 genes; no fitted intercept or centering, matching the current initializer.
- Same ridge penalty `0.01 * number of training identities`. No hyperparameter selection.
- Current response-SVD: top 128 right singular vectors of training Y, then ridge to those scores.
- Reduced-rank ridge (RRR): minimize `||Y-XB||_F^2 + lambda ||B||_F^2` subject to rank(B) <=128. Select V from the top eigenvectors of `Y' K(K+lambda I)^-1 Y`, K=XX'; use `B_ridge V V'`. Do not substitute the SVD of squared-shrinkage fitted responses.
- Uncompressed ridge uses the identical penalty and inputs as a diagnostic reference, not a guaranteed held-out ceiling.
- Primary endpoint: held-out identity-mean PD. Also report MSE, raw response energy, predictable regularized energy, subspace overlap, paired conditional bootstrap, support, per-identity scores, and training-objective validity.
- Gate: RRR must have strictly higher held-out PD than response-SVD in all three folds. Failure ends this hypothesis without more training or a penalty/rank sweep. TUNE/HOLD truth stays closed in this screen.
- Numerical check: compare the dual RRR projector with an independent whitened-primal SVD on synthetic inputs; verify ridge primal/dual parity, orthonormality, and RRR objective no worse than response-SVD.

## Conditional short joint-training follow-up

Only if the FIT gate passes, compare the two rank-128 initializers within the same fresh predictor, saved once at zero updates. Reuse declared existing FIT teacher/Family64/210-dimensional global response basis/donor/control assets unchanged; this is fresh predictor training, not a rebuild of those upstream assets.

Direct grouped memberships in both arms; old terminal route disabled as in the completed direct-program experiment; AG context remains trainable. Both U,V are trainable. Refit each initialization on all FIT responses, using the same untrained memberships as the screen. No backbone-error target. Same shared decoder, shapes, capacity, and U/V spectral caps 1.5. Calibrate both arms to the same attainable initial prediction influence (target 5% of FIT reference RMS, common lower target if either cannot attain 5%); maintain the existing 25% per-query program bound.

Use the full inherited objective with teacher alignment 1 and full-FIT reconstruction every update. Six matched minibatches of 128: order seed 123507, hiding seed 130918, CUDA training seed 343451. Fresh AdamW at .001 with inherited parameter multipliers; gains receive one example-weighted mean-gradient Adam update at .05. Clip global norm at 5. Retain AG/backbone/activity/decoder training and use the contracted decoder. Record identical batch/mask hashes and verify checkpoint replay.

Score both fixed initial and fixed six-update endpoints. TUNE is the development transfer endpoint; report HOLD only as repeatedly examined development evidence. Neither selects gain, stopping, rank, regularization, checkpoint, or additional training. Report whether the direction survives, including initial versus final contrasts; no automatic promotion based on this short screen.

## Execution and provenance

L4, CUDA-resident numerical tensors, vectorized operations, TF32 off, one CPU thread. Each numerical stage has a 90-second shell cap, shared concurrency group `direct-mil-crossfit-rico-l4`, and `cancel-in-progress: false`. Save completed stages and reuse them if only later stages fail. Publish code revision, protocol/input hashes, Actions receipt, artifact digest, measurements and limitations. The screen tests initialization under the fixed grouping, not a claim that group definitions or recurrence are optimal.
