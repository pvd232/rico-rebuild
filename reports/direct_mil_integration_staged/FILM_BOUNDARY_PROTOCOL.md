# One matched Family64+Control64 FiLM boundary test

Start from user-frozen C16: teacher/student123460, teacher25, student16,
TUNE0.3666266062642814, HOLD0.5901421284129432. Target remains HOLD0.595.

Replace only the multiplicative gamma input: from full240
(Family64+interaction112+Control64) to concat(Family64,Control64),128 dimensions.
Gamma remains a zero-initialized affine128-output map. Preserve the existing
full240 additive identity pathway, including the interaction112 weights and
their gradient path. Do not add another beta pathway or alter the teacher's
cell encoder,192-cell cap, attention, pooling, coefficient head or normalization.

Train one fresh restricted teacher25 with the same canonical initialization,
FIT bags, order seed+91, AdamW0.001/WD0.0001, batch128,clip5 and fading anchor:
weight1 through5, linearly to0.1 at15, then0.1 through25. Preserve the pinned
aligned response-frame SVD128 anchor. Freeze its keys, then train one fresh C304
student16 with the unchanged initialization, graph/GenePT, biological176,
withholding, VarPro, loss weights, rates and streams. Readout stays gain1 and
shift ridge10000. Reuse the verified full240 teacher/student as comparator.

Before fitting, check exact shared initial tensors and all FIT teacher outputs,
prove gamma is insensitive to interaction112 even with nonzero probe weights,
verify live additive interaction/control gradients and multiplicative
Family/Control gradients, and replay the frozen student predictions exactly.

User-authorized selection: treat TUNE PD differences up to0.00001 as tied.
Form the eligible set TUNE>=max(TUNE)-0.00001, then choose highest HOLD within
that set. Exact HOLD ties favor higher TUNE, then the retained baseline. Freeze
all predictions and the TUNE eligibility set before new HOLD scoring; record
the final HOLD-informed development selection afterward. This is not an
independent-test selection claim. No broader search, epoch sweep or calibration.

Keep teacher per-loss gradients/RMS/parameter-relative norms and conditioning
block magnitudes at0,1,5,15,25; student diagnostics every epoch; teacher-key
similarity and reconstruction/retrieval losses; and perturbation error profiles
using the unchanged FIT response bins and named biological families. Verify
new teacher keys and both students' predictions exactly in a separate process.
Publish all artifacts and selection receipts. Preserve the original frozen
baseline as the immutable comparator.
