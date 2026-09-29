# Focused follow-up: stop alignment from deforming the shared metric

The initial four-arm run36543551064 passed exact control/replay checks. Shared
metric alignment improved TUNE but lowered HOLD at weights1 and2. The metric
shifted slightly toward biology; this is not proof that metric deformation
caused the HOLD decline. The user authorized necessary calibration. This one
bounded, adaptive follow-up was designed after seeing those development outcomes.

Use the same shared embedding and all frozen inputs/settings. Detach W and H
only inside the alignment term. The student/graph still receive its gradients
through the current metric; W and H remain trainable through retrieval and
their existing anchors. Both sides still use the same live parameter values.
There is no second head, frozen copy, EMA, teacher update or inference change.

Run raw1 exact control, metric_stop2 (initial gradient matched), and metric_stop1
(half-strength). All use seed123460, teacher25, student16, H0.3x, W0.03x and the
same minibatch/withholding streams. Choose maximum TUNE among these three fixed
endpoints, freeze that choice before reading this run's HOLD, and report all
scores alongside the first run. Do not select between the two runs on HOLD.

Verify exact detached/live forward equality, response gradients through the
detached transform, absent alignment-only W/H gradients, baseline model and
optimizer parity, source immutability and saved-prediction replay. This closes
the short calibration sprint; no further sweep follows automatically.
