# Aligned fresh inference panel

Best fresh HOLD:0.5783550935341281, orthogonal_staged at epoch16 (tied with its response variant before their objectives diverge). The original baseline0.5802341478686899 remains the panel winner. Longer training, aligned targets, small FIT augmentation and query-only warmup did not preserve0.58.

| Arm | Best epoch | HOLD | TUNE |
|---|---:|---:|---:|
| gaussian_original_long | 16 | 0.577539064 | 0.347504049 |
| orthogonal_aligned | 32 | 0.577955640 | 0.348439719 |
| orthogonal_augmented | 32 | 0.578336826 | 0.348041754 |
| orthogonal_distill | 32 | 0.578168111 | 0.348391459 |
| orthogonal_original_long | 16 | 0.578218905 | 0.347954492 |
| orthogonal_staged | 16 | 0.578355094 | 0.348122106 |
| orthogonal_staged_response | 16 | 0.578355094 | 0.348122106 |

Aligned distillation substantially reduced FIT identity/KL losses without closing the HOLD gap. The original Gaussian continuation peaked near epoch16; more training alone was not the missing ingredient. All models started with fresh student/GNN/full-metric weights; teacher and upstream artifacts stayed fixed. The pure distillation arms used the frozen original student only as a FIT training oracle. No HOLD/TUNE inputs entered optimizer steps.

Source:860d3845d276405ced4700152c28e7b25252ea6c. Run36362793444 completed successfully. All43checkpoints, FIT reference targets and initializations replayed exactly (maximum replay error0). Orthogonal neutral-logit preflight error2.861023e-6 was within its declared1e-5 tolerance. All226cloud files verified; revision:549bdc7911530181fdadd0ac24e9ae1bbf88ba1e4d0899f8eed5bf3a63672a5b.

See results.json for all curves and losses, protocol.json and the repository protocol for training details, and model_manifest.json plus cloud_results.ref.json for exact checkpoints and input artifacts. Original freeze/pointer unchanged. A broader FIT-distillation and canonical fresh-initialization follow-up proceeds under the user's explicit authorization.
