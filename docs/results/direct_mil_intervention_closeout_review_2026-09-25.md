# Intervention closeout review

Verdict: **Approve execution of the measured closeout**. The failed no-op check is not considered resolved until the new measurements and exact same-context invariant pass. No retraining or model selection is authorized by this helper.

Reviewed all lines of these frozen candidates:

- `direct_mil_intervention_closeout.py`, SHA-256 `27737443b7476c195e91888804c0efd1980a6a3445ffe2048e95e4d9a9d3b026`, 139 lines. The final six-line expansion was reread before approval.
- `.github/workflows/direct-mil-intervention-closeout.yml`, SHA-256 `d6726cfeac8c2dcc8f4c26fc1c2c7f6df3a553ca81ae8fa417b02c686fde2932`, 42 lines.

The original model (`cf7c639c1986459c88360c0529227675b1d352403b1fe76ecd440ea7042c5091`) and panel (`918eabc963328cb102f44577e1bccec3e8805561c8160c07c57a9eb179fbc9bc`) remain unchanged. Original training run `36191366962-1` completed both 32-step fits and all six checkpoints, then failed during the late functional diagnostic's full-pipeline bitwise equality check. Small recomputation score differences suggest a numerical issue but do not establish its cause.

## Invariants checked

- Every existing checkpoint hash is checked. Original checkpoint loading validates its complete input/source hash mapping, exact configuration, initialization and arm/step/seed identity. Both selected models replay against saved prediction fields before closeout.
- The saved TUNE choices are recomputed from already-saved TUNE results and must match the saved freeze, including arm tie preference. The helper does not write the freeze and verifies its bytes are unchanged. HOLD values are descriptive post-selection measurements; they cannot change selected steps.
- The late encoder is called with scales one and zero for every node in identical chunks using a single shared basal context. `torch.equal` must pass for each pair and the maximum error must be exactly zero. Both results are saved before the gate; NaNs cannot pass through the maximum-error accumulator because the independent equality Boolean rejects them. A numerical tolerance cannot excuse a functional dependence in this observer.
- Separately, full-pipeline baseline repetition, message-scale zero, and baseline after the AG permutation are measured by numeric field and split. Actual maximum differences and Pearson Delta differences are saved before acceptance. The gates use the existing selected-checkpoint replay tolerance `1e-5` and a separate score tolerance `1e-6`. No tolerance increase or silent exception swallowing is introduced.
- Functional lesions recompute all query and FIT donor embeddings, use matching feature masks, and preserve controls and topology as intended. Existing early diagnostics are read and recorded by hash; late lesions and mechanism diagnostics are completed.
- The manifest records original inputs/sources, the new helper, completed outputs and closeout provenance. The workflow runs the original selected-checkpoint replay in a separate process after the helper and before publication. The numerical closeout file is protected by the manifest even though the fresh process rewrites the ordinary verification receipt.
- The workflow is limited to the exact existing run directory, requires the dedicated L4 label and hostname, checks out its exact Git SHA, has a 12-minute timeout, and uploads diagnostic JSON even after failure. It contains no training call.

## Findings and evidence

No actionable defect found in the reviewed helper/workflow. The reviewer independently ran `py_compile` successfully and inspected the original prediction, load/replay and selection interfaces. The helper reads the full original training Git revision from both selected checkpoints, requires agreement and the known `dbd5018` prefix, and records that full revision in closeout provenance.

Pending evidence: fieldwise measured errors, exact same-context equality, completed late diagnostics and independent selected-checkpoint replay on the L4. If any gate fails, the helper must fail and the numerical failure remains unresolved. Passing these gates establishes bounded numerical equivalence for this run; it does not establish a GPU-kernel cause, bitwise full-pipeline determinism, biological validity, or a performance benefit.
