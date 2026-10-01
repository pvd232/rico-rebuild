# Rank-64-only seed replication

The user narrowed the request to the winning rank-64 model on 2026-10-01 at 09:17:44 UTC. Replicate A3 only at the existing eight-pass endpoint: reuse seed 123460 and fit seeds 123461 and 123462 from fresh predictor initialization. No other arm is trained.

Each new seed uses the unchanged scientific source, inputs, objective, optimizer, five-percent initial program influence and eight complete FIT passes. There are 112 retained minibatch updates per seed, 224 new updates total, plus one discarded integration update per new seed. The two resident processes load their shared inputs once each. Expected L4 execution is 8–10 minutes; each stage has a 90-second watchdog and each seed a 15-minute absolute cap.

Report every seed and the mean and sample standard deviation (ddof=1) for identity-mean Pearson Delta on TUNE and HOLD. HOLD scoring is explicitly authorized by the user's preceding request. Both new predictions must be sealed before a separate CPU process reads HOLD truth. Do not choose a best seed or introduce new architecture comparisons.

This measures predictor initialization and training randomness with fixed upstream FIT-derived assets. HOLD is a development benchmark already consulted in choosing A3. These replicas do not constitute an untouched test, a multi-seed baseline comparison, or the later end-to-end rebuild from raw inputs.

The four hash-bound scientific files remain unchanged (combined SHA256 `0cf66c99e5da66d881ca81b6fd1da5e70afef05254458b1ebb0c9ed4dacc5646`). Fresh predictor hashes and eight epoch stream hashes must differ across seeds; the graph, response basis, family grouping and upstream references must agree. Checkpoint predictions must replay before scoring. The wider study remains paused outside this explicitly narrowed task.
