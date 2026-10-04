# Tensor-level objective correction — review pending

The previous metric accepted five already-weighted floats and summed them. It could not define or check how the objective was calculated. That interface is removed.

`rico.domain.shared_program.objective.compute_objective` now owns all five component formulas, their weights, reductions and total. Training calls it with differentiable tensors. The VIPER metric calls the same implementation on detached tensor inputs under `torch.no_grad()`. Scalar component dictionaries are rejected.

| Component | Definition preserved from the accepted recipe |
| --- | --- |
| Coefficient | 0.1 × batch mean of reliability × gene-mean squared error between decoded coefficients and matched responses × MSE scale |
| Gene correlation | 0.2 × batch mean of reliability × (1 − row correlation of gene prediction and target) |
| Retrieval matrix | 0.1 × squared Frobenius norm of (MᵀM − I), divided by matrix width |
| Alignment | Batch mean of reliability × (1 − cosine similarity of query and detached teacher key) |
| Reconstruction | 0.1 × existing FIT-wide fixed-target VarPro reconstruction loss, preserving its stopped-gradient ridge solution |

Reliability-weighted terms retain an ordinary batch mean, not division by the sum of reliability. The accepted floating-point summation order is preserved. The training correlation formula remains distinct from the canonical float64 torch Pearson-delta evaluation metric; evaluation was not changed.

The trainer assembles forward outputs once. Before each optimizer update, the stage records a tensor-level objective observation with epoch and global batch step. Epoch component averages remain diagnostic history. Measurement recomputes loss operations, including VarPro, but does not rerun model forwards or sampling. This introduces additional measurement computation; runtime impact has not been benchmarked.

## Targeted checks

Command: `PYTHONPATH=src python -m pytest tests/test_shared_program_objective.py -q`

Result: **9 passed in 1.70s**, CPU, torch 2.14.0.

- Exact component, total and gradient agreement with the pre-extraction equations in float32 and float64.
- Metric agreement with the differentiable objective; no RNG change, input mutation or gradient accumulation during measurement; original backward graph remains usable.
- Sensitivity to changes in each of the five tensor paths.
- Rejection of precomputed scalar terms, nonfinite objectives and invalid reliability axes.

These fixture checks do not establish CUDA training trajectory parity or full VIPER integration for this revision. Full verification is deliberately deferred until user review. No training or GPU startup was performed for this correction. Earlier run receipts remain historical evidence for source `184f29d8a27e9fdfc5f03d58eb10769133555b42`; no new benchmark score is claimed.
