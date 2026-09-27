# Direct-MIL go-forward configuration

**Ensembles are prohibited by explicit user instruction.** The go-forward model is one **F+C FiLM teacher + original spectral-G student**, K1, response gain1.1 and control-shift ridge penalty1000000.

Verified single-model HOLD: **0.5799592862**. The 0.58 target is **not yet reached** under the single-model constraint. The former0.5800509552 result required an ensemble and is excluded.

The authoritative [pointer](../configs/direct_mil_go_forward.json) identifies the [single-model freeze](../configs/frozen_direct_mil_fc_spectral_film_single_candidate_2026-09-27.json). The [architecture policy](../configs/direct_mil_architecture_policy.json) prohibits prediction and checkpoint ensembles in this stream. TUNE remains diagnostic only.

This is the verified single-model endpoint from run36304194670. Its student, teacher and teacher-key hashes are pinned, and its score reproduced exactly in a fresh process. Inference uses only the FiLM graph/student and its own FIT donor-key memory.

A bounded continuation test will assess whether the FiLM student can cross0.58 by itself. The earlier continuation negative result used the original additive teacher.
