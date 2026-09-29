# TUNE readout headroom — completed independent review

**Verdict: Approve. No open findings.** Approval covers this bounded diagnostic implementation, not model promotion or a claim that 0.62 is attainable. No predictor training or HOLD-label evaluation is authorized by this source.

**Boundary.** Base Git revision: `5a44137e3dd965f3309e8e6a2dd501f3be76e5fe`. Every source line, the workflow and relevant loader/readout/persistence callers were inspected, followed by review of all amended lines. Final candidates:

| File | SHA256 |
| --- | --- |
| `tools/direct_mil_readout_headroom.py` | `8137a07061e7e8a89caa6caed06c080c18f7a71e26688f58b3d6a6f9f40feafb` |
| `.github/workflows/direct-mil-readout-headroom.yml` | `5303289aadc7cfa618548f56ac52514865af3bfa3f32c82c54e3f65735713c08` |
| Pinned control loader | `356be4720c87894b39bf1ad12e822bdd068cf961dee63561f8e5ccafe1e142b8` |

**Source and split contract.** The pinned loader checks original input/source identities and supplies fixed FIT donor coefficients, teacher keys, decoder, predicted TUNE correction and TUNE truth. Its unlabeled HOLD inputs are discarded. The guarded NPZ loader rejects HOLD response members and records accessed members. Subsequent candidate loading reads only selected FIT representations, TUNE predictions, the manifest and TUNE freeze; it never opens HOLD predictions or labels. Candidate files must match their output manifest, relevant upstream hashes and perturbation axes. Final `prepare()` also explicitly checks equality of decoder-bundle and scoring gene axes, closing the preliminary shape-only integrity gap.

**Mathematics.** For centered decoder `Dc = U S Vᵀ`, the retained coordinates are donor `B = C V S` and target `(center(truth) - center(shift)) U`. The orthogonal residual contributes a constant to centered gene squared error. The unrestricted coefficient solution is the corresponding pseudoinverse projection. Discarded numerical modes are disclosed and the objective reduction is checked against reconstructed gene-space error.

The simplex projection uses the sorted cumulative-threshold solution. Translating every donor by its mean preserves the simplex objective because weights sum to one. For objective `0.5 ||wB-t||²`, the implemented gradient is `(wB-t)Bᵀ` and its Lipschitz constant is the largest eigenvalue of `BᵀB`. The acceleration update is standard FISTA. Per-row best feasible iterates are retained, starting from uniform weights and hash-verified actual model weights. The Frank–Wolfe gap `w·gradient - min(gradient)` bounds convex squared-error suboptimality; its relative denominator and finite-budget convergence status are explicit. The fixed budget is at most 1,000 batched iterations, with no new student fits or seed search.

The reported MSE-oracle Pearson scores are feasible label-informed diagnostics, **not Pearson ceilings**. The separate generous bound projects centered truth onto the span of every thin-U column plus the orthogonal component of that row's fixed shift. This enlarged linear space contains centered fixed-decoder predictions. Keeping all thin-U columns prevents a numerical-rank cutoff from falsely tightening the bound; extra directions can only loosen it. Numerical orthogonality/reconstruction checks and comparisons against actual/oracle Pearson scores qualify that calculation. Zero centered truth is handled explicitly.

**Observers and replay.** Analytic fixtures cover simplex feasibility and known coefficients, zero-shift span geometry, the optimality gap, rank deficiency, and a fixed-shift example where the MSE optimum has worse Pearson than another feasible coefficient. That counterexample directly prevents conflating the two objectives. Final Python syntax was checked. The review does not substitute tests for inspection or claim an unexecuted GPU result.

Actual coefficient and gene predictions must replay from saved embeddings and the frozen readout; mean TUNE must reproduce the saved freeze. Fresh-process verification rechecks file hashes and axes, simplex feasibility, reconstructed coefficients/predictions, every stored oracle Pearson/MSE/gap calculation, objective decomposition and the generous bound. It also checks unrestricted MSE does not exceed feasible simplex MSE. Verification explicitly does not certify optimality when the recorded gap has not converged.

**Execution.** Numerical solver arrays remain in float64 on the input GPU, with batched perturbation operations; only fixed iteration/model loops and bounded reporting return to Python. The workflow checks out the dispatched Git SHA on `mantra-rico-l4-regular-2`, runs CPU fixtures, computes the diagnostic, performs fresh-process verification, and publishes only after a verified receipt. It permits no learned model updates or automatic promotion. Commit these exact reviewed bytes and this receipt before dispatch; runtime failures or unresolved optimization gaps must remain visible in the result.
