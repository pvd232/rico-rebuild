# F+C teacher architecture panel — 2026-09-27

## Scope and independent variants

All four arms retain F+C teacher identity, original response64, latent128, four attention heads, 192-cell maximum, fixed cell sampling, original 176D Family64+PPI112 student, K=1, aligned scoring/loss, cluster control predictor, shift penalty1000 and the original scoring population.

| Arm | Change | Initialization |
|---|---|---|
| baseline | Original additive conditioning and attention pooling; key=normalize(pool) | Cached F+C pairs from run36290638911 |
| mean_pool | Convex mixture of masked mean and attention pool; one global learned mean share | Mean share0.1, attention share0.9 |
| film | h=(1+gamma(F+C))*response_embedding + original_identity_embedding; gamma is affine128→128 | Gamma weights/bias zero; exactly original forward initially |
| key_projection | Key=normalize(W*pool), coefficient decoder still reads original pool; W is bias-free128×128 | W=identity; original initial forward |

No variants are combined. This isolates each proposal within the current teacher architecture.

## Matched training and selection

- Seeds123460,123461,123462. Nine new teacher/student pairs; reuse and replay the three previously trained F+C baseline pairs.
- Teacher40 epochs, unchanged FIT LOO selection at epochs1/5/10/...40. Student16 epochs with unchanged optimizer, objective, family-weighted retrieval and student initialization.
- Common initial parameters are equal within each seed. New modules do not advance the common RNG stream. Batches use the same seed offsets.
- Mean blending intentionally changes the initial forward by introducing10% mean pooling; its common tensors remain identical. FiLM and key projection preserve the baseline initial function.
- Select the highest mean TUNE among variants with a positive mean TUNE change and wins in at least2/3 paired seeds; otherwise retain baseline. Ties retain earlier arm order.
- Canonical checkpoint seed is123460, never selected by HOLD. Save the TUNE decision before new HOLD scoring; report all12 TUNE/HOLD scores, seed mean/sample SD and paired changes.
- HOLD has already been inspected in earlier work. This remains exploratory; three seeds do not establish independent-test performance.

## Preflight and review

1. All inherited initial state tensors must match baseline exactly. FiLM/key projection must match the initial forward within1e-6; setting the mean gate near0 must recover attention-only pooling within1e-6.
2. Reordering cells and changing masked padding must preserve outputs within2e-6.
3. Every new parameter must receive a finite nonzero gradient on a fixed probe.
4. Altering the key projection must change keys while leaving coefficient-head outputs exactly unchanged.
5. Source comparison requires the copied teacher-training function to be identical to the inherited implementation except for its diagnostic callback. All losses, optimizer, lagged memory, masks and selection stay identical.
6. Replay cached baseline teacher keys and all six saved student prediction fields. Check all three baseline TUNE/HOLD scores.
7. A separate process reloads all12 teacher/student pairs and the frozen shift matrices, regenerating predictions within1e-6.
8. Save a verified ViperCloud snapshot of weights, predictions, keys, diagnostics, source and input hashes. Pin the selected experimental reference separately.

## Diagnostics

Measure pooling on all FIT bags: normalized entropy, effective cell count (1/sum(weight^2)), effective fraction of available cells, and maximum cell weight. For mean_pool, record raw attention and effective blended weights separately plus the learned mean share. For FiLM, record learned gamma norms and magnitudes. For the key projection, record deviation from identity and singular values.

Across seeds, correlate pairwise teacher-key cosine similarities on a fixed128-perturbation FIT subset. This comparison is invariant to a shared rotation of a seed's latent space and is descriptive, not a selection criterion.

Teacher and student randomness both vary; upstream representations, response geometry, control estimates and split membership remain fixed. Adding capacity to FiLM and the key projection is part of those architecture changes. Do not interpret a single favorable seed as a confirmed gain.
