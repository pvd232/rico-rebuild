# Learned retrieval metric protocol, September 27, 2026

User-authorized bounded comparison following the pinned single F+C FiLM + original spectral-G model, canonical HOLD 0.5802341478686899. No ensemble, coefficient correction, teacher retraining, new upstream descriptor or scoring-population change.

## Panel

One unchanged baseline plus four matched eight-epoch arms, evaluated at epochs 1/2/4/8 (17 checkpoints total):

- scales_only: frozen graph/student; learn two positive score scales initialized at 5 and 4.
- metric_only: frozen graph/student; learn one shared 192D projection and positive temperature.
- metric_joint: identical metric, trained jointly with the graph/student.
- student_control: train the graph/student with the original fixed scorer, controlling for extra training.

All arms start from the same frozen epoch-17 student and minibatch order. The three requested variants are accompanied by the continuation control. Seed 123460; shuffle seed 123489. Frozen encoders run in evaluation mode and are checked byte-for-byte after fitting.

## Metric and objective

Query input is concat(normalize(q128),normalize(Family64_query)); donor input is concat(frozen_teacher_key128,normalize(Family64_donor)). Both are transformed with the SAME live projection, normalized and compared by dot product / temperature. Donor-side projections are recomputed with gradients each minibatch. Donor coefficients remain fixed.

W0=diag(sqrt(5)*I128,2*I64), tau0=1/9. This exactly represents the old score mathematically. Floating-point initial scores must agree within 1e-5; coefficients, weights and gene predictions within 2e-6.

Use W=(diag(exp(d))+U@V.T)@W0, with d zero (192 parameters), U zero (192x8), V seeded N(0,1/192) (192x8). U and V are both learned. This retains the full initial 192D geometry and adds coordinate rescaling and rank-8 mixing; it does not compress the score to eight dimensions. Temperature is exp(offset)/9, initialized with offset zero. There are 3,265 learned scorer parameters in each metric arm.

The original student objective is preserved: raw coefficient MSE +0.2*(1-coefficient correlation)+1-cos(q128,teacher_key128). Add metric proximity 0.1*||W-W0||F^2/||W0||F^2 to metric arms. Identity loss remains in the original 128D space and is constant in frozen-student arms. There is no residual head and no additional 0.25 response-loss term from the previous residual experiment.

Fresh AdamW: encoder LR1e-4 and WD1e-4; scorer parameters LR1e-3 and WD0. Batch128; gradient clip5. Fixed response gain1.1 and control-shift ridge1e6. Teacher, original keys, donor values, descriptors, graph topology, controls and decoder stay fixed; learned W is part of inference.

## Review and completion gates

Before fitting: verify the parent artifact/input hashes; reproduce original predictions; verify every arm's initialization against baseline; verify exactly zero self-donor weights; require finite nonzero gradients through metric query and donor outputs, diagonal, zero-start left factor, temperature and the joint student. The right factor initially has zero gradient by construction because the left factor starts at zero; it becomes trainable after the left factor moves. No query response enters a predictor input. The copied graph inherits its original query-response exclusion; upstream descriptor cross-fitting guarantees are unchanged from the parent.

Record separate FIT loss terms, HOLD/TUNE, effective donor count, top-10 overlap and total-variation/KL distance from frozen donor weights, learned scales or metric movement, and all checkpoints/predictions. Epoch losses are sample-weighted. Selection uses HOLD as a development criterion per user direction, with TUNE diagnostic. Report all arms and checkpoints, and do not claim independent-test or multi-seed evidence.

Fresh-process replay verifies every saved checkpoint, predicted coefficients, queries, weights, gene predictions and scores, and rebuilds the shift from its saved readout parameters. Replay errors are reported separately from numerical initialization/parent-parity differences. ViperCloud publication requires successful replay and verifies every file. GitHub artifact upload is omitted because repository artifact storage was exhausted; logs, cloud and small repository receipts retain evidence. The frozen go-forward pointer is not automatically overwritten by this exploratory panel.
