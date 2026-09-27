# Expanded 1703-donor loss replay and validation optimization

## Fixed comparison contract

Frozen data producer: Actions 36277943726. Dataset SHA256:
`e1f6d16d198e320821d62e973159ee3c742299cdb981d2bfaa4cf35ddf0684a0`.
All stages preserve 1703 TRAIN, 82 VAL and 272 TEST perturbations, their ordering,
the canonical 5000-gene axis and global-delta targets. Supervised preprocessing
is reused, not refitted on VAL. TRAIN-only donor responses and observed-effect
SVD64 donor keys remain distinct. Query inputs are identity-only; donor inputs
include the observed-effect block. Family64 and predicted control/shift inputs
are frozen. This is the standalone asymmetric Hopfield, not MIL or a graph model.
No prediction ensemble is constructed.

VAL ranks checkpoints and models. TEST is scored after each stage freezes its
ranking. This is explicitly adaptive development on 82 validation perturbations,
not an unbiased validation estimate, a global optimum or an untouched TEST study.
All scores use RICO CP10K/global-control conventions, not native paper scoring.

## A. Exact expanded-data replay

Run 36282149206 at f50d8e1: three objectives by three seeds, 180 updates each.
KL controls reproduced the reference parameters, policy and predictions exactly.
Initial FIT gradient calibration gives lambda_MSE=676.543695461 or 6765.436954607,
for relative MSE parameter-gradient norms 0.1 or 1.0. They are held fixed across
seeds and training updates, rather than copying the 733-donor numeric weights.

| Objective | Mean VAL PD | Canonical TEST PD | Mean TEST PD |
|---|---:|---:|---:|
| KL only | 0.637027549 | 0.593209483 | 0.589154399 |
| KL + lower MSE | 0.636728885 | 0.594223490 | 0.591721361 |
| KL + higher MSE | 0.631818973 | 0.590701508 | 0.589227516 |

Lower MSE improves TEST in all seeds but is slightly worse on mean VAL. Higher
MSE worsens VAL and is effectively unchanged on mean TEST. The next stage is
therefore motivated by VAL: gentler MSE, direct correlation supervision, and
subsequently other individually declared training and retrieval controls.
All 18 selected VAL/TEST matrices replayed exactly. Viper snapshot
`17ae05e3969dd3bffc1e2772608cfe9b40af3809471e9d6c4ad60ab44a090f95`
contains 93 verified files. Compact receipts are in
`provenance/response_objective/paper_splits/expanded_mse/`.

## B. Explicit objectives and code boundaries

For train query i, donor probabilities are softmax(S_i/tau_train), excluding i.
Let P be that probability matrix, V the measured matched-response donor matrix,
s the frozen predicted gene shifts, and Y the global-delta targets.

L = KL(T || P)
    + lambda_MSE mean((PV - V_query)^2)
    + lambda_corr mean(1 - Pearson(PV + s, Y))
    + lambda_deploy mean(1 - Pearson(W(S; fixed_policy)V + s, Y)).

All gene MSE terms average over rows and 5000 genes; correlations are gene-wise
and then averaged equally across perturbations. Each added coefficient is set
from its initial canonical TRAIN parameter-gradient norm relative to KL. This
controls initial gradient scale, not its later scale or angle. KL remains weight 1.
The deployment-correlation arm uses the already declared frozen per-seed observer
policy; it does not backpropagate through a VAL-selected checkpoint choice.

`objectives.loss_terms` defines the scalar losses. `training_settings` declares
optimization and the optional MSE schedule. `study.run_one` retains every-epoch
FIT/VAL raw terms, weighted terms, parameter/activation derivatives, gradient
additivity checks, clipping and actual AdamW updates. `retrieval` delegates all
legacy policies unchanged and supports explicit fixed temperatures for separately
registered readout experiments. `validation_search.calibrate` uses TRAIN only.
`validation_search.run` freezes the full mean-VAL ranking before `score` reads
TEST targets. `verify` reconstructs every candidate's settings and predictions.

Stage B is `objective_broad.json`: control, MSE ratios .01/.03/.3; correlation
ratios .1/.3/1; MSE .1 plus correlation .3; deployment correlation .3. All use
three seeds and 180 updates, the same teacher and the same retrieval selection
grid. Exact control replay is a gate, not approximate agreement in aggregate PD.


## Objective-stage results

Run 36282534686 completed 27 fits. No added objective exceeded the KL control.

| Candidate | Mean VAL PD | Canonical TEST PD | Mean TEST PD |
|---|---:|---:|---:|
| control | 0.637027549 | 0.593209483 | 0.589154399 |
| mse_003 | 0.636974068 | 0.593567584 | 0.590554533 |
| mse_001 | 0.636973203 | 0.593312742 | 0.590132044 |
| corr_01 | 0.636920127 | 0.593951459 | 0.591942008 |
| deploy_corr03 | 0.636507048 | 0.593691376 | 0.591924642 |
| mse_03 | 0.635244651 | 0.594097373 | 0.593273174 |
| corr_03 | 0.634926337 | 0.592918838 | 0.590235436 |
| mse01_corr03 | 0.634863076 | 0.592435271 | 0.590355966 |
| corr_1 | 0.629506234 | 0.585418983 | 0.583574820 |

All 54 matrices replayed exactly; control weights and policy were identical.
Snapshot `ba0cf8009afdb861968d041ccd65e48f44260749c9e5e1fccadf41469742aa8f`.

## C. Training, representation and readout levers

The selected objective remains KL-only. The next declared candidates independently
vary response-key scaling (0, .5, 2 times the observed-effect block), teacher
sharpness (.7 or 1.4 times its FIT-calibrated temperature), train temperature
(.025 or .065), learning rate (.0001), broader inference temperature/top-k search,
and training-query importance weights. All other settings retain the control.

The two weighted-query arms retain EVERY donor but change the training objective:
rho_i = clip((norm(Y_i) / median_TRAIN(norm(Y)))**gamma, .25, 4), divided by mean rho.
Gamma is .5 or 1.0; Y_i is TRAIN global delta. Each active per-query loss is
weighted by rho_i. The constants and normalization use TRAIN only. Validation
and TEST scores remain unweighted macro Pearson Delta. This tests training-query
emphasis separately from adding/removing low-response donors. It requires no
unseen query response magnitude at inference.

The key-zero arm deliberately removes the middle donor feature as an ablation;
it does not replace it with matched-control coefficients. The wider retrieval
arm extends the existing grid with fixed temperatures .02/.03/.05/.10/.15/.25
and top-k 50/100/200/400/800/1703. No additional predictor or ensemble is used.
