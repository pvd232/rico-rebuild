# MIL checkpoint prediction startup

The fresh native MIL training completed at `b1ab81b0`. Standalone prediction
initially differed from its saved evaluation output by at most 8.34465e-7.
`mil_prediction` loaded CUDA tensors before `seed_all` set the cuBLAS workspace.
The repair sets the same workspace before the first CUDA input load. The new
regression test observes that ordering. No training stage was repeated.

The selected tests cover the prediction CLI, orchestration and native publishers:

```bash
.venv/bin/python -m pytest -q tests/test_model_pipeline.py tests/test_string_interactions.py tests/test_mil_certification.py tests/test_hopfield_publication.py
```

All 20 tests passed. Pyright exited 0 with zero findings. Repository-wide active
scans cover 286 Python files: Ruff formatting, Ruff lint and Pyrefly each exited
0 with zero findings. Archived scans cover 49 files: Ruff formatting exited 1
with 37 files requiring formatting; Ruff lint exited 1 with 629 findings;
Pyrefly exited 1 with 528 findings. These archived failures match the preceding
turnkey-CLI reports; archived source and diagnostic settings were unchanged.
Full reports and both file lists are retained beside this file.

On the L4, Pyright passed, all eight pipeline tests passed and the final active
Ruff checks passed before separate prediction. Prediction values, perturbation
IDs and gene IDs then matched native evaluation exactly. CPU evaluation
reproduced HOLD 0.6245667841450133. See the
[run result](../../../experiments/fresh_training_20261007/results.json).

This exercise covers new MIL teacher/predictor weights from the existing prepared
inputs, standalone checkpoint inference and CPU scoring. It does not establish
a fresh original-source rebuild, fresh Hopfield training or independent
confirmation. Frozen model and benchmark pointers were not changed.
