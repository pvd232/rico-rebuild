# Frozen annotation experiment: code review

The only architectural intervention is `annotation.requires_grad_(False)` immediately after its usual initialization, before optimizer construction. Shape remains [6757,176]; all 1,189,232 annotation values retain their original seeded initialization. The flag is serialized in Architecture, so strict checkpoint reconstruction restores the freeze. Old checkpoints default to trainable annotations.

Control and direct supervision use identical frozen annotations. Existing graph projections, typed relation operators and student parameters remain trainable. Direct loss, alpha=.01, initial gradient calibration, teacher schedule, masked query stream, fixed proxies and TUNE-only stopping are unchanged from f9a616f6. No Family64, residual shortcut or readout predictions are added to the student.

Reviewed optimizer coverage: backbone construction filters requires_grad; frozen vectors therefore receive neither Adam updates nor weight decay. Initialization order/RNG is unchanged. CUDA checks require exact initial state and predictions versus the trainable-vector architecture, frozen table hash after optimizer step, remaining graph gradient connectivity, masking, envelope derivatives and strict reload. Training verifies the annotation hash after every pass. Both jobs must pass gates on their launch commit.

Interpretation: this tests whether adapting annotation-specific vectors contributes to overfitting. Frozen random vectors can still distinguish annotations, and shared operators remain expressive; a negative result would not establish that all memorization routes are absent. Full student TUNE selects checkpoints; direct-readout TUNE is diagnostic. HOLD is scored only afterward. No cloud uploads, cleanup or final snapshot file.
