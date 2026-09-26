# Concatenated teacher identity — September 26, 2026

Run one new arm: Control64 + PPI112 + learned KNN–PPI–GNN/GenePT64, concatenated in that order (240D), through the existing identity MLP 240→256→128. Add its 128D output to each response cell before four-head self-attention. Response64 and its 64→256→128 encoder stay fixed. Family64 is not an additional block in this 240D input.

Reuse the exact frozen per-block values from the eight-arm panel, including FIT-based Control64/graph scaling and original PPI112 scaling. No extra normalization or descriptor training. Validate split axes, exact Family64/PPI baseline values, all upstream hashes, and finite dimensions. Save the concatenated values and source hash.

The first identity projection widens; every common initial parameter stays identical. Seed123460, original teacher40-epoch budget/FIT-LOO checkpoint rule, original student16-epoch budget, student176 descriptor, scorer/Family64 cosine, raw memory, decoder and control shift stay fixed. Reuse and verify the prior baseline teacher, retrain its student as a parity gate. Reload new teacher/student checkpoints and require prediction parity.

Record TUNE ranking before opening HOLD truth in this run; report both HOLD scores and a paired 2,000-resample perturbation bootstrap. Prior-panel HOLD has already been seen, so this is a follow-up screen, not a fresh untouched holdout. No promotion or parameter tuning.

Pre-execution review: this only changes teacher identity conditioning; no held-out response labels enter training. Existing trained graph descriptor carries the same upstream FIT/cross-fitting limitations. The first layer gains (240-64)*256=45,056 parameters. Identical saved block scales are retained, so the 112D PPI block contributes more coordinates than either 64D block. This is a direct concatenation test, not a block-weight search.

Execute through the existing mantra-rico-l4 GitHub runner with a 300-second numerical limit and ten-minute job limit. Persist checkpoints to ViperCloud after verification; upload compact result artifacts to Actions.
