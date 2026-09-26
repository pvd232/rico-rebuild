# Response-cell input ablation: protocol and code review

Base source: 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a.
Frozen reference: aligned_legacy@16, seed 123460, HOLD 0.574751385138619.
Authorized CUDA host: mantra-rico-l4. No local numerical experiment.

Compare the original standardized SVD64 response-cell input to standardized full 210 response coefficients and full 5000 matched-control gene residuals. Each feeds the same input->256->128 cell MLP and then the original additive identity conditioning, four-head self-attention and MIL pooling.

The full coefficient vector is residual @ W @ inverse(W.T @ W + .001 I), before the existing SVD64 compression. The gene arm uses the matched-control residual itself, not raw counts. Each representation uses column means and standard deviations from its FIT perturbation-level aggregates; no TUNE/HOLD cell input is used. This compares the full standardized representations, so it does not separately isolate truncation from the change of coordinate basis/scaling.

Reuse the hash-pinned teacher 64 and reproduce its keys from the frozen cells. Retrain the 16-epoch student and require canonical TUNE/HOLD parity within 2e-6. New teachers use the original 40-epoch FIT-only objective and FIT leave-one-out checkpoint rule. Every student uses fixed 16 epochs and the aligned T=.20, Family weight 4 scorer. TUNE ranks the three completed arms; no HOLD labels are opened until that ranking is written.

Review completed before launch:
- Exact upstream file hashes, donor order and student feature axes are asserted.
- The same deterministic selected FIT cell rows and padding masks are used in all arms.
- Reprojecting full 210 back to 64 is checked against the original input.
- Input widening preserves every common initial teacher parameter exactly. New first-layer weights use a separate fixed seed and appropriate fan-in; common biases match.
- Original teacher coefficient/gene/retrieval/correlation losses and lagged donor bank, optimizer, batch seed and checkpoint rule are retained.
- Student architecture, initialization, batch order, objective, raw donor memory, decoder, shift and gene metric are unchanged.
- Source paths and transforms are saved; teacher and student checkpoints are reloaded and predictions/keys checked.
- Bootstrap intervals describe perturbation sampling at one seed only.
- Additional parameters are 37,376 for 210 and 1,263,616 for 5000; attention latent width remains 128. Thus parameter count is not held fixed.
- No hyperparameter sweep or production promotion.

Results are recorded in cell_input_ablation_20260926/RESULTS.md. Checkpoints and predictions were saved and verified in the cloud snapshot recorded there.
