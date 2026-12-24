# Control-state systems benchmark and scientific ablations

## Questions

1. How much time and memory does the resident CUDA implementation save against
   common library implementations at comparable numerical accuracy?
2. Does adjustment consistency between cNMF and NNLS, or the control-matching
   rule, change perturbation prediction quality?

These are independent questions. A runtime improvement does not establish
a better biological estimator.

## Verified RPE1 reference workload

| Stage | Input | Existing RICO L4 measurement |
|---|---|---|
| cNMF and exact consensus | 11,126 control cells × 2,000 genes; 12 restarts, rank 30, 500 iterations | 38.9032 s; realized 21 programs |
| NNLS | 184,260 projected cells × 2,000 genes, fixed 21-column bank | 155.9136 s; max KKT 1.11497e-6 |
| Matched response construction | 1,776 FIT/TUNE perturbations; 11,126 control donors; 21 coordinates; 4,113 response genes | 190.55 s; all 1,776 convergence checks passed |
| FIT-only geometry | 1,694 FIT means and 166,110 FIT cell rows | 16.54 s; 4,113 × 128 basis |

These are prior native run times from the pinned RPE1 experiment, not
matched comparative measurements. See [transfer inventory](CELL_LINE_TRANSFER_INVENTORY.md).

## Matched systems comparison

Run with the same pinned inputs on the same L4 host: host CPU library, native
GPU library when supported, and RICO's CUDA implementation. Record library
versions, CPU model and thread count, GPU/driver, exact input and source hashes,
repeated synchronized wall-clock times, peak host RAM and GPU memory, transfer
bytes, and numerical quality. Include one warm-up and at least three timed
repeats; report cold setup separately. Retain all raw measurements.
Separate stage I/O, solver-only timing, and end-to-end timing. Do not call a
CPU-versus-GPU comparison an implementation-only speedup.

### Factor discovery and consensus

- Commodity NMF: [scikit-learn NMF](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html),
  multiplicative-update solver with Frobenius loss, rank 30, 12 independent
  restarts, exactly matched starting factors when testing iteration throughput.
  Set alpha_W = 0, alpha_H = 10 / number of cells, l1_ratio = 1 to match RICO's
  program penalty; scikit-learn scales the H penalty by the number of samples.
  Also report its coordinate-descent solver as a strong time-to-quality baseline.
- Isolate the batching/compilation benefit by comparing sequential eager GPU
  updates with batched eager and batched compiled updates using identical
  initialized factors, update order, precision and iteration count.
- Consensus: use the same 360 normalized candidate factors and ten starts
  from the same seeded k-means++ sampler; compare scikit-learn Lloyd K-means
  against exact GPU Lloyd iterations. Retain the same >=70% restart coverage
  rule. Report candidate-level objective, final inertia, partition agreement
  (up to permutation), stable program count and aligned reconstruction error.
  Measure the Lean certificate separately and inclusively. Do not compare
  different candidates as an exact consensus implementation benchmark.

### Fixed-basis projection

- [SciPy NNLS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html)
  independently solves each row with an active-set algorithm. Give it the
  exact 2,000 × 21 decoder, 2,000-dimensional normalized expression rows,
  and float64 arithmetic. Use one-thread and host-core-parallel baselines,
  plus the existing CPU and compiled CUDA RICO solver.
- Benchmark fixed subsets of increasing size and the full 184,260 cells.
  Report solver wall time, coefficient difference, objective, RMSE, and
  maximum KKT residual. Verify on the actual rounded coefficients; do not
  trade off accuracy silently for throughput. Report iterations and early
  termination rather than forcing an active-set solver to run 1,500 steps.
- The first native pilot uses 256 cells from each of control/FIT/TUNE,
  fixed seed 20261224, single CPU thread and three repeats; it compares
  independent SciPy and resident-algorithm CPU results with the already
  archived CUDA coefficients. This is correctness/benchmark plumbing
  evidence, not the full GPU performance claim.

### Matched controls

- [POT unbalanced Sinkhorn](https://pythonot.github.io/gen_modules/ot.unbalanced.html)
  NumPy and Torch backends, same per-perturbation cost matrix from
  control-only whitening, squared Euclidean distance per program,
  uniform masses, epsilon=0.5, marginal relaxation=1.
  Explicitly select entropy regularization (POT defaults to KL in current
  versions). Match initial scalings for fixed-iteration comparison where
  supported; disclose stopping-criterion and kernel-floor differences.
- Compare 60-update timing and time to a common accuracy criterion. Check
  normalized donor weights, matched-control means, row mass, residual
  accuracy, peak memory and runtime. Measure covariance/whitening,
  cost construction, Sinkhorn and barycentric expression multiplication
  separately, then measure the same complete FIT/TUNE workload. Include
  distinct perturbation sizes and all 1,776 problems; no HOLD response
  or HOLD selection.

## Scientific ablation: adjustment consistency

Fix RPE1 and K562 splits, the same control-gene panel, response axis, model
architecture and training budget. Match seeds and report ranks and coverage.

| Arm | cNMF control input | NNLS projection input |
|---|---|---|
| A (current) | mito/IEG residualized, per-gene shifted controls | raw CP10K-log1p expression |
| B (consistent adjusted) | same residualized/shifted control matrix and same bank as A | all eligible cells transformed using the **same control-fitted** means, scales, regression coefficients, and gene shifts |
| C (consistent raw) | raw normalized control expression, same control IDs/panel | raw normalized expression |

A vs B holds the bank fixed and isolates application of the transform. B vs C
compares the coherent adjusted and unadjusted estimators. A vs C is also
useful but changes bank fit. An explicitly mismatched raw-bank/adjusted-input
negative control is optional.

To implement B, persist the control-only covariate mean/scale as a typed
transform record alongside the existing regression coefficients and shifts.
The IEG gene mapping, regression design order and fitted gene axis must be
bound to the source metadata. Fit nothing on treated cells. Applying a
control-fitted shift to treated expression may produce negative targets;
NNLS constrains coefficients, not target signs. Do not silently clip negative
values. Test control-row replay against the published residual matrix before
any ablation. Preserve the current default pipeline.

## Scientific ablation: reference matching

On a fixed control-state bank/transform, compare global mean subtraction,
unrestricted matched OT, hard same-GEM OT and the previously tested soft-GEM
cost penalty. Record donor coverage/effective count and convergence, and keep
the scoring truth's global-control mean fixed across arms. In RPE1, audit
the 56 GEM groups and controls in every group before hard matching; treat
missing donor groups explicitly. If a matched arm wins on TUNE, freeze the
configuration before the final HOLD evaluation.

First select using TUNE only. Report KKT, reconstruction, rank/stability,
matched-control shift, per-perturbation response norms, TUNE Pearson-delta
and paired seed uncertainty; do not use HOLD to select any variant. Source
K562 FIT exposure must be reported for cross-line evaluation.

## Native CPU pilot result (2026-12-24)

Verified run `01MAKBT48ERTSSPSE0QATQKCP8` on the arm64 Mac, 768 actual
RPE1 cells (256 each of control, FIT, TUNE), 2,000 genes, 21 programs,
one CPU thread, three in-memory solves. SciPy 1.18.1, PyTorch 2.14.0,
NumPy 2.5.3. Same original bank digest
`00577d63a77f990af1fa7cab06d208a433cdad338bd45e10d7465421845d2c75`.
Sample ordered cell-ID digest
`93df60daad679b1a6a37f07357099676e17540e4ab3a4dd59da392fa9badba44`.

| Solver | Wall seconds (three repetitions) | Median | Mean RMSE | Maximum KKT violation |
|---|---|---:|---:|---:|
| SciPy active-set | 0.547860, 0.537194, 0.538985 | 0.538985 | 0.390677445106 | 1.34e-14 |
| RICO CPU projected gradient | 0.171946, 0.105349, 0.105237 | 0.105349 | 0.390677445106 | 7.84e-7 |

Median same-hardware pilot speedup: 5.12×. Both objective values agree to
the displayed precision (119123.532597314). Maximum coefficient difference
is 9.404e-7 and returned RICO coefficients are byte-identical to the
corresponding saved CUDA coefficients. The RICO result converged after the
fixed 1,500 iterations. Data loading is excluded; decoder preparation and
solver execution are included. This is a pilot, not a large-scale or GPU
speedup result. Operational stage wall time including input verification
is longer than the measured solver-only interval.

Two focused tests passed and the CUDA-only check was skipped on the Mac.
Repository-wide reports in `/tmp/rico-control-stack-benchmark-validation`:
350 active files, Ruff 215 findings and Pyrefly 275 errors/41 warnings;
53 archived files, Ruff 629 findings and Pyrefly 621 errors/73 warnings.
The two additional warnings are missing SciPy type stubs for the commodity
benchmark's imports, not new type errors. No diagnostic settings changed.

## Native control-adjustment pilot (2026-12-24)

Run `01MAKC14GCZ2DPAMNXJJPBAQRJ` recovered the frozen control-only
adjustment and replayed all 11,126 × 2,000 source residuals bitwise exactly.
Run `01MAKC7026HAKF5585W1EDBN7S` compared 256 cells per split using
the identical bank and ordered cell sample as the NNLS benchmark.

| Split | Mean coefficient L2 change | Median coefficient cosine | Negative adjusted expression |
|---|---:|---:|---:|
| Control | 7.9981 | 0.872233 | 0% |
| FIT | 7.4569 | 0.892737 | 0.176953% |
| TUNE | 7.6773 | 0.878465 | 0.011523% |

No zero coefficient vectors in either condition. The adjusted solves all
converged, maximum KKT violation 6.774e-7. The target expression is not
clipped. The pilot establishes a substantial change in state coordinates,
not a predictive improvement. Next compare the complete matched-control
response and fixed-budget TUNE models; do not select on HOLD.

The adjusted projection is opt-in (source commit `5eb01567`), with the
baseline raw projection unchanged. Exact result SHA-256:
`dcc8bee025b94a8bfee690a259c7b3ba9ca9768ddc2c918f35b1418a697ef506`.

## Native paired CPU and L4 benchmarks (2026-12-24)

Same real RPE1 cells, source bank, 2,000 genes and 21 programs; one CPU thread, three repetitions, in-memory solve, data loading excluded.

| Cells | SciPy CPU (s) | RICO CPU (s) | RICO L4 (s) | SciPy/L4 | Max coefficient difference |
|---:|---:|---:|---:|---:|---:|
| 768 | 0.3830 | 0.1710 | 0.2042 | 1.88× | 9.4e-07 |
| 3,072 | 1.5751 | 0.9875 | 0.3059 | 5.15× | 9.43e-07 |
| 12,288 | 6.4511 | 5.0318 | 0.4966 | 12.99× | 9.53e-07 |

All six native runs converged with equal RMSE to SciPy. Full timings (including cold CUDA runs) and independently verified cloud copy receipts: [native evidence](../experiments/rpe1_nnls_benchmarks/records/nnls-benchmarks.json). GPU median is based on three repetitions and includes decoder preparation; no claim of end-to-end pipeline speedup.

## Full native matched-control adjustment comparison (2026-12-24)

The adjusted projection and response geometry run `01MAKDSTSHVK0V0BDRFKF4FN7W` converged for all 184,260 control/FIT/TUNE cells and all 1,776 perturbation-local transport fits. Solver-only adjusted projection time 166.59 s; peak 4.46 GB. The native paired comparison `01MAKG4XMJKP7GYNKYP8H44DS5` verified bitwise-identical global scoring truth and matching axes.

| Split | Perturbations | Median cosine | Mean L2 change | Raw mean norm | Adjusted mean norm |
|---|---:|---:|---:|---:|---:|
| FIT | 1694 | 0.999217 | 0.282700 | 6.466610 | 6.589603 |
| TUNE | 82 | 0.999200 | 0.279346 | 6.388533 | 6.517375 |

Despite substantial coordinate changes in the control-adjustment pilot, response directions remain nearly identical. Norms rise modestly. This does not establish a predictive benefit; matched predictive ablation remains pending. [Native comparison evidence](../experiments/rpe1_benchmark_evidence/records/01MAKG4XMJKP7GYNKYP8H44DS5-results.json).

## Commodity transport, NMF and certified consensus benchmarks

Native transport run `01MAKHY4EJWXT1N01B5CFAM283`; identical 128 × 11,126 float32 cell cost, entropy regularization 0.5, relaxation 1, fixed budget 60, three repetitions.

| Device | POT median (ms) | RICO median (ms) | Speedup | Relative plan L1 difference |
|---|---:|---:|---:|---:|
| cpu | 150.633 | 115.212 | 1.31× | 1.24e-07 |
| cuda | 57.342 | 17.116 | 3.35× | 1.89e-09 |

Both devices produced identical transported mass 7.876052856; difference is agreement relative to POT, not proof of one solver's superior accuracy. No end-to-end speedup is implied.

Factorization/consensus run `01MAKJ9D2MPTQDEMVH3G8GXQGH` used 11,126 × 2,000 control residuals, rank 30, four shared initializations and 100 iterations with L1 program penalty 10. CPU uses four threads; L4 timings exclude initial inputs and the second solve is warm.

| Method | First solve (s) | Warm repeat (s) | Mean objective | Mean RMSE |
|---|---:|---:|---:|---:|
| sklearn_mu | 16.2253 | — | 1511429.6 | 0.364183 |
| sklearn_cd | 21.5854 | — | 1446382.7 | 0.357458 |
| sequential_eager | 0.4743 | 0.3154 | 1542743.9 | 0.364225 |
| batched_eager | 0.5930 | 0.5978 | 1542744.1 | 0.364225 |
| batched_compiled | 4.9786 | 0.5935 | 1542744.1 | 0.364225 |

RICO sequential eager is fastest at this size, but objective quality is not equivalent to sklearn; CD has lower reconstruction error. This is a fixed-iteration runtime/quality comparison, not a matched-objective speedup. Batched and compiled modes do not improve warm time here.

Exact consensus, ten common starts, 360 × 2,000 candidates: sklearn median 0.01275s, RICO exact fit median 0.03571s plus separate Lean certificate median 1.81990s. All ten Lean certificates verify the exact integer inertia and the specified Lloyd execution for the represented inputs, not a globally optimal clustering. The separate sklearn floating-point inertia comparison differs by at most 4.12e-13; that difference is not an error in the exact certificate. The exact method is slower at this small size; its advantage is verifiability. Lean 4.37.0 release SHA-256 verified, checker compiled from the pinned source before the native retry.

[Compact verified benchmark receipts](../experiments/rpe1_benchmark_evidence/records/commodity-benchmarks.json).
