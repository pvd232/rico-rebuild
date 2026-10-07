# Restricted FiLM baseline lock

**Latest decision:** the user subsequently restored and froze full240 FiLM.
[Authoritative final baseline](FULL240_FINAL_BASELINE_LOCK.md).
Earlier decisions below are preserved as history.

The user explicitly promoted restricted Family64+Control64 FiLM on 2026-09-29,
superseding the earlier near-tie selection. The canonical go-forward pointer now
resolves to this checkpoint. No additional training or calibration was run.

| Baseline | TUNE PD | HOLD PD |
|---|---:|---:|
| Restricted FiLM, teacher/student seed123460 |0.3661651138618522|0.5903061120551993|

The additive teacher pathway retains Family64, interaction112 and Control64.
Teacher25, student16, C304 learned scorer, graph/GenePT, 20% donor withholding,
VarPro, gain1 and shift ridge10000 remain fixed. Teacher keys and student
checkpoint are pinned together. Their existing replay checks have maximum error0.

## What the previous 0.591080 mean means

| Student seed, previous fixed full240 teacher | HOLD PD |
|---|---:|
|123460|0.5901421284129432|
|123461|0.5923696944674782|
|123462|0.5907296294212931|
|Mean|0.5910804841005716|

That result is retained. It is a mean across separate student runs, not an
ensemble or a single checkpoint score. It applies to the previous full240
teacher. The restricted-FiLM architecture has one measured teacher/student seed;
its multi-seed mean is not yet measured. No additional seed run is required by
this baseline promotion.

## Artifacts and scope

[Authoritative frozen receipt](../../../archive/configs/frozen_direct_mil_restricted_film_baseline_2026-09-29.json)
and [go-forward pointer](../../../archive/configs/direct_mil_merged_go_forward.json).
The original full240 frozen receipt and the original experiment selection
receipt remain unchanged as historical records. The experiment results remain
HOLD-informed development evidence. The 0.595 target has not been reached.

Existing full240 standalone inference bundles remain historical artifacts;
they must not be presented as the newly promoted restricted-FiLM model.
This promotion freezes the already verified restricted teacher/keys/student
and predictions; it does not export a new standalone bundle or deploy a service.
