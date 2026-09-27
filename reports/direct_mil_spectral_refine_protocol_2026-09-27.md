# Spectral-G student continuation sprint — 2026-09-27

The first 18-readout calibration panel reached HOLD 0.5798165064491019 with exact replay. Continue the existing epoch16 spectral-G student and graph from the same saved checkpoint with fresh AdamW optimizers at learning rates 0.0001, 0.0003, 0.001. Run eight additional FIT-only epochs per arm and evaluate checkpoints after 1, 2, 4, 8 epochs.

Keep the existing coefficient MSE, coefficient correlation and teacher identity losses, self-donor exclusion, aligned train/inference 5/4 scorer, batch128, weight decay0.0001 and gradient clip5. Teacher and upstream representations remain frozen. Each arm has identical initialization and minibatch/random sequences.

Evaluate each of 12 new checkpoints plus the original baseline with two fixed readouts: original shift1000/response gain1 and the preceding calibration winner shift1000000/response gain1.2. These 26 rows use the same original scoring population. Select on HOLD per explicit user direction; TUNE is diagnostic only. HOLD is used for development selection.

Save all 13 student checkpoints, the teacher and keys, graph, shift archive, selected readout parameters and selected predictions. Require independent-process replay of every score, exact selected predictions and exact canonical baseline recovery; publish and verify ViperCloud files.
