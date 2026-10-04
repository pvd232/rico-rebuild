# Direct gene supervision: first-pass code review

Reviewed before launch: gene_supervision.py, training.py, runner, CUDA gate, workflow, biological graph and response decoding interfaces.

The sole treatment change is an auxiliary objective on the existing biological gene states. G has shape [2057,176]; FIT roots select X [1703,176]. FIT observed response coordinates V have shape [1703,64]. FIT column means and standard deviations define Z. No Family64 predictions or TUNE/HOLD outcomes enter this fit.

With N=1703, K=64 and alpha=.01, solve W=(Z'Z+N alpha I)^(-1) Z'(V-mean(V)). The optimized objective is mean((ZW+mean(V)-V)^2)+alpha*sum(W^2)/K. The ridge term is essential for the envelope derivation. Detaching optimal W while differentiating Z, including its FIT mean/std, gives the derivative of this minimized objective. The solver is Cholesky with positive regularization, not an explicit inverse.

Once, on the first actual training objective, lambda is set to ||dL_task/dG|| / ||dL_direct/dG|| and frozen. Control computes identical diagnostics but applies zero direct weight. The two jobs retain fixed annotation proxies, identical initialization, RNG/masking, teacher schedule, optimizer, and stopping. Readout predictions never enter the student. Probe TUNE scores are diagnostics only; student TUNE selects checkpoints. HOLD is accessed after selection.

Review findings addressed: included ridge penalty; preserved feature-standardization derivatives; detached observed targets; rejected zero/nonfinite calibration; persisted frozen calibration in report/checkpoint/snapshot; retained all existing masking; no inference parameters or inputs added. No cloud transport or final snapshot file in the sprint runner. Source remains pinned and checkpoints remain local.

Required CUDA gate: envelope vs full-solve gradient, directional finite difference, normal-equation stationarity, detached targets, unchanged control gradient after calibration, real graph gradient connectivity, finite optimizer step, frozen decoder basis, hidden-response poisoning, legacy-input poisoning, identical initialization and exact checkpoint replay. Each run must pass its gate on the launch commit before training. Gate receipts contain numerical errors and connected parameter names.

Limits: this is one paired seed and one prespecified alpha/gradient scale. A gain tests whether direct response supervision helps; it does not establish a unique cause of the earlier gap or commit the long-term architecture to ridge regression. Biological graph stays fully resident; existing query/response packs are retained because full response-graph autograd exceeded L4 memory in the prior measurement.
