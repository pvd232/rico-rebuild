# Shared-metric distillation: bounded implementation and calibration

Use the frozen merged teacher25/H0.3x/student16 baseline, canonical seed123460,
TUNE0.36663203299193164 and HOLD0.5907602484196287. Reuse its hash-pinned frozen
teacher keys and every upstream artifact. Four fresh, matched16-epoch students
use identical initialization, minibatches, donor withholding and optimizer.

Replace only the alignment term with cosine distance between the query and
teacher key after the existing shared retrieval embedding. This calls the same
`TransferStudent.embed` used at inference: normalize response and H176->64,
concatenate, apply the one shared W192 and normalize. Teacher response keys are
detached; W and H receive gradients from both branches. There is no new head,
extra projection, separate target metric, or teacher update.

At W=I, identical biological identity on both sides makes metric-space cosine
distance half the raw response cosine distance. Therefore compare:

| Arm | Alignment | Weight | Purpose |
|---|---|---:|---|
| raw1 | Raw response cosine |1| Exact frozen-baseline training control |
| metric2 | Shared retrieval geometry |2| Primary: match initial response gradient |
| metric1 | Shared retrieval geometry |1| Small alignment-strength calibration |
| raw0p5 | Raw response cosine |0.5| Separate reduced strength from geometry |

Keep H LR0.3x, W LR0.03x, temperature LR0.1x, existing Gram/H anchors, student
schedule,20% coherent donor withholding, exact VarPro, graph/GenePT, response
frame, control shifts and gain1 fixed. This is distillation alignment within
the existing learned scorer, not joint teacher/student fitting or a change to
the teacher's original training objective.

Preflight checks the weight2 loss/response-gradient identity at initialization,
fixed teacher target, live W/H gradients, zero self-distance, finite complete
objective gradients and hidden-donor mutation invariance. The raw1 training
must reproduce the frozen model, optimizer and predictions tensor-exactly.
Inspect response/biology metric energy, singular values, raw/metric alignment
and retrieval sensitivity to a fixed FIT response permutation to detect a
metric that reduces alignment merely by ignoring response coordinates.

Select maximum TUNE at fixed16 from the four predeclared arms (exact ties favor
their listed order), save and hash the choice, then report all HOLD outcomes.
Paired contrasts metric2-raw1 and metric1-raw0p5 address the geometry hypothesis.
All fitting uses FIT. HOLD remains a development endpoint. Replay all saved
predictions in a fresh process and publish source/receipts. The frozen baseline
pointer remains available; no automatic promotion follows this one-seed screen.
