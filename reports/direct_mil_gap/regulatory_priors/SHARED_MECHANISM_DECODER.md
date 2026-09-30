# Shared mechanistic expression decoder

Status: implementation complete; GitHub Actions integration pending.

The previous model changed predictions by only about 0.03% RMS when its new
mechanism input was removed. Its final HOLD score was essentially unchanged.
That result did not establish whether the acquired biology was useful. The
readout accepted a finished expression prediction, gave the mechanism a
0.04/13 multiplier, and stayed within a small distance of its initial function.

This candidate replaces that readout. All 210 retrieved response coefficients
are multiplied by their corresponding gene-basis loadings, without summing
them to a finished prediction. These 210 per-gene features and all 13 typed
mechanism channels enter one learned dense 64-unit representation. A paired
SiLU activation and a single learned output map predict expression. There is
no output skip. The inherited control shift remains part of the evaluated
readout in every arm. The 64-unit hidden representation is learned compression;
it is not asserted to preserve every useful interaction among its 223 inputs.

Both input blocks have equal aggregate energy on a fixed 128-query FIT
calibration batch. Initialization recovers the inherited linear factor sum
and an activity pattern with 50% of that sum's FIT RMS, through mixed hidden
units. This deliberately substantial scale tests learnability; it is not a
biological effect-size assertion. No TUNE/HOLD outcomes or FIT response targets
set the calibration. The 50% initialization is not a permanent lower bound.

Both decoder maps have absolute spectral norms capped at 1.5. Their distance
from initialization is unrestricted. The fixed output scale is recorded.
The original AG evidence-map bounds of 1 remain in place. The entire AG
heterograph, process/signaling/stress/RNA activity graph, and shared decoder
optimize jointly. The evaluated expression correlation objective trains the
new parameters; teacher alignment remains 1 and does not directly supervise
the activity branch. Family64 and response-supervision exclusions are unchanged.

The control has the same decoder, initialization, parameter inventory, and
optimizer schedule, with the mechanism input zeroed. Real and target-shuffled
evidence are the other two arms. The null preserves per-query channel coverage
and norms. This control isolates the biological input from the added decoder
capacity; it is not an unchanged historical baseline. The historical baseline
remains a separate reference.

The first Actions job is capped at 90 seconds for the GPU check, with three
updates per arm. It checks direct expression-loss gradients into activity
relations, process-source gains, terminal effects, and both decoder maps;
actual parameter movement; finite gradients; prediction sensitivity before
and after training; all-GPU activity state; absolute gain bounds; identical
initial parameters and training/hiding streams; strict checkpoint replay.
The mechanism must retain at least 5% of the calibration prediction RMS and
the real arm must improve its FIT monitor to qualify for a full run. These
are functional checks, not evidence that the real prior beats its null.

If the check passes, the fixed full comparison has 16 epochs/224 updates per
arm. The backbone continues at 0.0003, then 0.0001 after epoch 8; it does not
restart at 0.001. New parameters use 0.001 then 0.0003. All arms use the same
schedule. TUNE and HOLD are reported for every arm and for mechanism-disabled
evaluation. HOLD is development evidence after repeated inspection. Endpoint
and gate are fixed before outcomes; no checkpoint is chosen on HOLD.

Code: `src/rico/domain/shared_mechanism_decoder.py`.
Runner: `tools/check_shared_mechanism_decoder.py`.
Actions entry points: `shared_decoder_check`, `shared_decoder_full` in
`direct-mil-regulatory-graph.yml`.
