# F+C: graph PPI topology and per-cell control input — September 26, 2026

Keep the F+C teacher identity (128→256→128), four attention heads, FIT cells, raw response memory, decoder, control shift and aligned scorer. Baseline TUNE=0.34968700789299684, HOLD=0.5775650573789615, from the completed combination panel.

Five arms:
1. F+C baseline with response64 cell input and original student176.
2. Same frozen F+C teacher; graph-augmented student uses the original spectral-PPI topology.
3. Same frozen F+C teacher; graph-augmented student uses the exact frozen PPI112 descriptor for its PPI cosine neighbors/weights.
4. F+C teacher with each sampled cell's control-program coefficients replacing response64; original student176.
5. F+C teacher with response64 concatenated with those control-program coefficients; original student176.

The graph has top4 PPI neighbors, positive cosine weights raised to .35, two message steps, Family64 KNN16 response seeds, and GenePT64 added only to unknown nodes. FIT root responses are excluded from all seeds and ego-graph occurrences. The graph's original spectral topology must replay exactly. Only the source of PPI neighbor vectors changes between the two graph arms. The PPI112 matrix is assembled in catalog order using the same split/HGNC mappings as the original graph. Report neighbor overlap and zero-positive-weight cases.

G does not enter the F+C teacher identity itself. Here the requested graph is appended to the student (176+64=240D), where G was originally learned. Graph and student train jointly with the current aligned objective for16 epochs, identical initial parameters and batches, and frozen F+C teacher keys. Both graph arms use GenePT. This is distinct from appending a frozen G to the teacher identity. Save the learned G states for future comparisons.

For the cell ablations, use the validated control_state.npz from states/1500. These are per-cell nonnegative control-program estimates from observed FIT expression, not the perturbation-level Control64 probability vector. Check their typed coefficient digest against the matched-residual metadata. Join by unique cell ID, verify FIT/perturbation labels, and select exactly the same even-spaced maximum192 cells and padding mask as the baseline. Standardize new control coordinates using only the selected FIT cells. Save raw/standardized cell inputs, transforms, IDs and row maps. The unchanged response64 retains its original scaling.

Use seed123460 and the original40-epoch teacher/FIT-LOO selection rule, followed by16 student epochs. Common initial weights and biases are identical; only the input projection weights change for new cell dimensions. Graph weights and the two student initial states match exactly. Verify the zero graph-input block initially preserves the original student's function within1e-6.

Retrain the baseline student and replay its frozen teacher. Reload all saved new teacher/student checkpoints and verify predictions. Rank on TUNE before opening HOLD truth in this run; report all HOLD scores and paired perturbation bootstrap differences, including PPI112 graph versus spectral graph. Prior HOLD has been seen. No promotion or new stopping/hyperparameter search.

Pre-execution review covers split and cell axes, frozen descriptor hashes, common initialization, original graph replay, self-exclusion, consistent training/inference scorer, and checkpoint reloads. The graph and cell changes are tested separately to isolate their effects. Upstream FIT-trained/non-cross-fitted representation limitations persist.

Numerical execution uses the existing mantra-rico-l4 runner with a420-second cap; the whole workflow has a ten-minute limit. Publish verified checkpoints to ViperCloud and upload compact Actions results.
