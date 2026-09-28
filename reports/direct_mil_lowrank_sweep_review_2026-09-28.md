# Low-rank rate/epoch sweep review

Pre-execution review of the new module, workflow and publisher. The existing frozen factory, baseline receipts, and previous experiment code remain unmodified.

- Grid is21 trajectories, not21 times all six seeds. Duration is read from the declared per-arm limit. Checkpoints are exactly the declared prefix of0/16/32/48/64. Confirmation uses only the three screen finalists plus the locked reference on five other pairs, sharing trajectories when possible.
- Distinguishes student scaling, factor/student rate ratio, and absolute temperature schedule. The latter stays fixed when student learning changes. Unit-student ratio0.03 exactly matches the frozen schedule. Preflight reproduces the previous full-matrix optimizer step and checks temperature schedule independence.
- Reuses the reviewed I+UV^T model, effective-W penalty, parametrization caching and diagnostic gradient checks. Factory maps sweep names to the exact rank factory; loss settings are registered explicitly. The predictor and replay instantiate the same parameterization from checkpoint config.
- Fresh teacher trained once per seed inside each phase and shared among its matched arms; frozen thereafter. No model states or keys from historical predictors are consumed. Score-parity assertions read historical scalar receipts only after the corresponding training step.
- Baseline runs first and parity is checked at every applicable endpoint. Common random streams preserve batch/donor-mask ordering; deterministic identity/factor initialization preserves starting scores.
- Fixed all-pair summary implementation: the old summary assumed two student seeds and would fail in a one-pair screen. The new summary handles actual observed pairs. Publisher validates the explicit checkpoint count instead of assuming five per confirmation trajectory.
- Confirmation selection is pinned before dispatch in the repository and embedded in its protocol. Selection endpoint is never updated from confirmation scores. Every result remains visible, including slower/unstable/worse choices; no best-seed selection or ensemble.
- Temporary output uses empty shared memory to avoid repeating the full-boot-disk failure. Persistence is not claimed until all files are published and verified in ViperCloud. No existing checkpoint/data/cache is deleted.
- Compile checks precede dispatch. Runtime preflight and all-checkpoint fresh replay are required; numerical gates are not waived. Effective matrix movement is logged because matching nominal factor LR does not match functional update size.
