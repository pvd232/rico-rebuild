# Fresh response learning: narrow temperature refinement

The preceding warmer/slower metric screen reached approximately HOLD0.579686
with a full metric at student epoch16. This short follow-up fixes the student
stage at16 epochs and narrows the initial-temperature range around that signal.
Every teacher and student is trained from fresh initialization again; no prior
model state or target is reused. Only fixed verified input data are reused.

Three primary arms use full learned192x192 metrics initialized at identity,
equal response/family geometry and learned temperatures starting0.11,0.115,0.12.
Teacher/student initialization seed is123460. A fourth arm repeats the fixed0.115
recipe with fresh teacher/student seed123461. Both the teacher response/identity
layers and student MLP must differ in the second initialization; canonical graph
identity/zero initial values remain deterministic. Data and minibatch streams
are held fixed. Each seed's teacher is freshly trained within this run and
selected by FIT-only leave-one-out correlation.

The teacher stage is unchanged:40 minibatch epochs, original observed-response
reconstruction plus leave-one-out retrieval. Student LRs are0.001 for8 epochs
then0.0003 for8. The metric LR is one tenth of those values. Retain the raw
coefficient MSE,0.2 correlation loss, within-run teacher alignment and neutral
Gram-matrix regularization. No input noise and no old predictor supervision.

Joint refinement then uses teacher LR1e-5, student1e-4 and metric3e-5 for32
full-FIT updates. Every teacher key is current, with exact recomputed gradients
through teacher and student retrieval. Checkpoints: student0/4/8/12/16 and
joint1/4/8/16/32. There are40 saved single-model checkpoints.

The matching0.12 arm controls the earlier transition to joint learning. This
panel also changes the joint metric LR relative to the preceding run; it does
not isolate temperature alone. Distinguish student-stage and jointly updated
scores. No ensembles, no previous-predictor weights/probabilities/queries/hints,
no changes to the fixed upstream data or readout. HOLD is adaptive development
selection; a second initialization is not an independent evaluation population.
