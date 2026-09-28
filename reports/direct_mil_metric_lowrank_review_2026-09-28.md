# Low-rank metric implementation review

Review scope: experiment code and dedicated workflow, before L4 execution. Runtime gates are part of the run; compilation alone is not treated as training verification.

- Preserved the locked student optimizer, loss terms, full-matrix control and teacher schedule. The sole experimental parameterization is I+UV^T. The original identity parameter is frozen and excluded from the optimizer; only U/V and the existing temperature are metric parameters.
- Avoided dead initialization: U=0 but V orthonormal. Private CPU RNG preserves model and episode streams. Rank8 and rank16 share nested initialization directions. Preflight verifies loss/prediction equivalence and nonzero U then U/V gradients.
- Retained the exact effective-matrix Gram penalty. No substitute factor penalty or rank-dependent coefficient. Preflight checks the chain rule dL/dU=(dL/dW)V and dL/dV=(dL/dW)^T U after an update.
- Resolved an autograd hazard: fetching a parametrized matrix again creates a new tensor. Diagnostics run inside parametrization caching so the differentiated W is the W used by retrieval and the penalty. Cached scopes end before optimizer steps. Parameter gradients are checked unchanged by probes.
- Logged both ambient W gradients and actual optimizer-factor gradients, plus W movement and clipping. This avoids pretending that equal nominal learning rates produce equal functional steps. Capacity and parameterization-induced optimization remain coupled in interpretation.
- Both query and donor embeddings use the same live W. Teacher is frozen during student learning; donor hiding remains consistent through retrieval, graph clamps and KNN proxies. Auxiliary decoder remains training-only.
- Checkpoint construction and loading retain U/V, identity and optimizer state. Every checkpoint is reconstructed from its variant and replayed in a separate process. Full-matrix endpoints must match the frozen recipe before either low-rank result is interpreted.
- Dedicated workflow targets regular-2, uses deterministic CUDA/BLAS settings, trains a short12-trajectory panel, then replays, verifies cloud persistence and exports report JSON. Source and protocol are archived with outputs. Disk checked before dispatch (4GB free); estimated panel is below2GB.
- No frozen pointer, historical checkpoint or unrelated experiment is edited. Confirmation is conditional on the declared gate; no exhaustive rank/rate sweep.

GitHub requires a new workflow to be registered by a push before branch dispatch is available. The workflow therefore uses a narrowly scoped push trigger for its own module/workflow, alongside explicit dispatch; this registration push launches the authorized initial screen. Report-only commits do not launch training.
