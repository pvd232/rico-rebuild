# Matched heterogeneous context comparison — 2026-09-25

Decision: do not promote this graph variant. The existing Control64 student remains better at mean TUNE 0.347858 / HOLD 0.574710. The 0.62 target has not been reached.

## Results

Nine fits completed: three arms × seeds 123460/123461/123462. All selected epoch 8 from the frozen 8/16/32 schedule. Sparse-only had two TUNE seed wins but negative mean gain. Added losses had positive mean gain but only one seed win. Neither met the predeclared eligibility rule; dense remains the selected graph arm. The historical student comparison is not a single-variable causal ablation.

| Model | Mean TUNE | Mean HOLD | HOLD seed SD |
|---|---:|---:|---:|
| Existing Control64 student, historical reference |0.347858|0.574710|—|
|Dense context|0.329265|0.549283|0.006413|
|Sparse context|0.329234|0.549344|0.005642|
|Sparse + AdaPert losses|0.329995|0.549995|0.006804|

| Paired HOLD contrast | Mean change | Crossed 95% interval |
|---|---:|---:|
|sparse adapert minus dense|+0.000712|[-0.004622, +0.006277]|
|sparse adapert minus sparse|+0.000652|[-0.004816, +0.006877]|
|sparse minus dense|+0.000060|[-0.003356, +0.003659]|

Every interval includes zero. Intervals use 2,000 crossed seed/perturbation bootstrap draws and omit model-selection uncertainty. HOLD has been observed repeatedly and is a development surface. This run opened its HOLD truth after recording the TUNE freeze.

## Failure statistics

Pooled context became nearly constant in direction across perturbations. The final identity/query still retain variation. This is consistent with the residual node path carrying identity while context adds little perturbation-specific information; a causal bypass ablation was not run.

| Arm / seed | TUNE context cosine | Context stable rank | Identity stable rank | Noisy train selected mean | Deterministic TUNE median |
|---|---:|---:|---:|---:|---:|
|Dense context / 123460|0.99992454|1.516|9.158|2057.00|2057|
|Dense context / 123461|0.99995273|1.138|8.295|2057.00|2057|
|Dense context / 123462|0.99991840|1.492|8.234|2057.00|2057|
|Sparse context / 123460|0.99995625|2.587|8.588|210.49|853|
|Sparse context / 123461|0.99995059|1.414|7.808|209.94|799|
|Sparse context / 123462|0.99995857|2.387|7.977|210.63|819|
|Sparse + AdaPert losses / 123460|0.99996865|2.403|9.180|210.65|856|
|Sparse + AdaPert losses / 123461|0.99997669|1.958|8.542|210.37|833|
|Sparse + AdaPert losses / 123462|0.99998498|2.596|7.584|209.65|714|

Sparse deterministic selection has seed/arm medians of 714–856 nodes, versus about 210 during noisy training. Fallback is zero. LayerNorm addresses scale, but does not make these selected sets equivalent.

The loss-arm signed-DEG projection collapses in every seed: stable rank 1.00414–1.00452 and pairwise cosine 0.99476–0.99530. The identical initial projection retained by arms without that loss has rank 6.345–7.375 and cosine 0.0410–0.0472. Decreasing alignment loss therefore does not establish useful response alignment. A bias-free map prevents a constant learned bias, but not domination by a shared response direction.

Shuffling GenePT with graph vectors fixed changes contexts by mean row L2 only 0.038–0.067. Selector gradients are nonzero, roughly 0.0026–0.0039 at selected checkpoints. This is not a disconnected selector. Every tested TUNE trajectory peaks at epoch 8 while further optimization lowers training loss. More epochs did not improve transfer.

## Method and literature boundary

All arms share safe bounded binary priors, FIT block-RMS normalization of continuous priors, four-layer/two-head heterogeneous GATv2, corrected mixed relation attention, absent-relation masking, residual identity, GenePT queries, predicted Control64, and fixed teacher/memory/decoder/correction. No direct learned Family64 student input or Family64 identity cosine remains. Family64 is still upstream of Control64, correction and the historical teacher.

FIT-only DEG labels use 197,151 matched-control residual cells, 1,427 perturbations and 5,000 genes. Producer hashes, axes and means were checked. The declared test is a two-sided one-sample t test with unadjusted p<0.05, since AdaPert does not specify its exact training test. Median DEG count is 477; Huber delta is 0.03622370638. Cells are treated as independent conditional on frozen OT matches; this is not a replicate-aware biological DE claim.

Non-DEG Huber uses decoded matched-response genes without the separate global-control shift. Signed alignment uses exact 2(1-cos). This is an adaptation inside a fixed MIL readout, not AdaPert's jointly trained expression decoder or TxPert Exphormer-MG. The residual identity path can bypass pooled context, which matters to interpreting this degeneration. Full AlphaGenome vectors were not tested in this phase. These findings do not reject the original papers or AG/GenePT generally.

## Review, execution and preservation

Actions 36174478400 / job 108201633748 completed successfully on mantra-rico-l4-regular-2. Source commit: 5ac4dda543b957ae6b6fd8498daf27d9148a2137. Independent exact-byte reviews approved both the statistical builder and model/panel/workflow before launch. Repairs covered cell-variance provenance, zero-row cosine diagnostics, prepared topology and cardinality-matched straight-through gradients.

Static training tensors remained GPU-resident and graph/response operations were vectorized. No source-cell ingestion occurred inside a fit. One-time statistics took 47.7 seconds; nine fit loops took 710.2 seconds total, about 75–82 seconds per 32-epoch fit. Observed GPU process use was 1,491 MiB; measured first-backward Torch allocations were approximately 0.89–0.90 GiB. These are observed measurements, not a claim that every kernel was profiled.

All nine selected models were reloaded in a fresh process. All 99 saved prediction-field comparisons matched exactly, with maximum absolute error 0.0. No production promotion occurred.
All 166 published files (714030847 bytes) were verified. Viper revision: 882033518e85b34ea9fb3ae78410b5e039a114737d2aa32fc6c87b665265d79a. Prefix: experiments/direct_mil_press_graph/36174478400/.

The accompanying JSON retains every checkpoint and per-seed diagnostics. A separate TUNE-only, no-training readout-headroom audit distinguishes decoder/donor restrictions from failure to predict useful weights. Its oracle scores are label-informed diagnostics, never deployable model scores.

## Completed TUNE-only readout diagnostic

The no-training audit completed in 11.53 seconds and passed fresh-process verification. With the same donor memory, decoder and shift, a label-informed feasible mixture reached TUNE Pearson Delta 0.534579, versus roughly 0.329–0.330 for the graph students. Unrestricted coefficients reached 0.595867; the generous decoder-plus-shift span bound was 0.596749. These are TUNE-only diagnostics, not deployable predictions or HOLD ceilings. The 1,000-step simplex solver did not meet its strict gap tolerance for most rows; its attained score is feasible and its median/max relative gaps are 0.000108/0.000547.

This demonstrates substantial headroom within the donor dictionary and decoder. It does not prove the current cosine logits can express every oracle mixture. The next targeted work should repair context/alignment degeneration and selection consistency before the requested full-vector AlphaGenome initializer comparison. Detailed mathematical and provenance records are in direct_mil_readout_headroom_2026-09-25.md/.json.
