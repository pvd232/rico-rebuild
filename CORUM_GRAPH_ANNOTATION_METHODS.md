# CORUM graph annotation after baseline promotion

The user selected the CORUM direct-student removal as the working baseline on
October 4, 2026 UTC. Both matched seeds improved TUNE directionally. Seed 123464
scored TUNE 0.664603656 and HOLD 0.621092629; seed 123461 scored TUNE 0.664476542
and HOLD 0.622612396. The original removal bootstrap intervals crossed zero;
promotion reflects the user's choice of the simpler architecture and directional
replication. The authoritative receipt is
`configs/frozen_corum_student_removed_baseline_2026-10-04.json`.

## One new route

Keep the student Family64 contribution removal and all existing process inputs.
Read the authenticated CORUM complex IDs and query membership edges already in
the declared mechanism graph. Deduplicate membership pairs, map query names to
the response graph's gene axis, and average 64-dimensional learned complex
embeddings over each gene's memberships. Add these annotation messages to gene
seed states before the two existing response-graph layers. Regulatory regions
and genes without membership receive an exact zero. This is annotation-to-gene
delivery; complex states are learned parameters rather than pooled cell responses.

The 881 complex embeddings have 56,384 trainable parameters and start at zero.
Initialization consumes no additional random draws. The common parameters and
initial predictions must match the baseline exactly. Embeddings train from FIT
objectives with the existing backbone learning rate and weight decay. The
membership matrix stays on the GPU, and its matrix product is reused across all
graph packs in each objective. Existing donor exclusion and response masking
apply without alteration. External memberships carry no TUNE/HOLD responses.

Teacher inputs and training, Family64 graph proxies, process memberships and
decoder, direct student inputs, Interaction112, control predictions, noise,
precision, and the response basis retain their baseline values. Configuration
`corum_annotation=real` activates the route; `off` replays historical models.

## Short comparison and decision

Run only fresh seed 123464 and reuse its completed removal reference. TUNE
patience is three, meaningful improvement exceeds 0.0001, minimum passes is zero,
and the existing 32-pass schedule remains the ceiling. The matched negative rule
is retained. HOLD is evaluated at the TUNE-selected checkpoint as a diagnostic.
The full-data CUDA integration gate is capped at 90 seconds. Actions owns the
fit on mantra-rico-l4-regular-2; the workflow has a 30-minute safety limit.

The integration gate checks bitwise identical initial predictions/common
parameters, source membership coverage, finite gradients, nonzero annotation
gradients and updates, fixed response basis, and strict checkpoint replay.
The completed fit checks the common teacher trajectory and input hashes. Record
paired perturbation bootstrap intervals and preserve model/evidence in ViperCloud.
This one-seed screen leaves the promoted removal baseline in place. Any promising
gain requires a later matched seed and shuffled-membership control before a
biological-specificity claim. No additional fits are launched automatically.
