# Cell-level information and training cohort

## Question

Does the privileged teacher benefit from variation among cells of a perturbation, particularly when its population-level response is weak? Can the additional 970 perturbations alone support generalization?

The previous retention study (VIPER 01MANZ9E7VCAQ8EFJXP0JSFKKN) establishes a benefit from retaining the full FIT cohort; it does not isolate the contribution of cellular variation. The additional cohort's median split-half correlation is 0.095 versus 0.538 for the published 733 (VIPER 01MANASZY2W4QSMGM0FS8Z2FZ3).

## Design

Reuse the nine full and nine published-only cell-bag controls. Train three new conditions, each with all three original outer FIT folds and seeds 123464–123466 (27 new fits).

| Teacher observations | Published 733 | Additional 970 | All 1,703 |
|---|---|---|---|
| Individual cell responses | Verified earlier | New | Verified earlier |
| Repeated population mean | New | Deferred | New |

The 970-only arm excludes all published *development* perturbations, not the frozen inner or outer queries. Each fold retains 610, 597, or 593 additional perturbations, respectively. Refit every response-derived input and memory on that retained development cohort. The excluded perturbations remain prior-only graph context, with no response observations or donor entries.

For the two mean-only conditions, reuse the exact authenticated preparation artifacts and learned identity features from the corresponding earlier control. For each FIT perturbation p, let x_pi denote its projected, state-matched cell response. Replace every individual cell input to the privileged teacher by the same vector:

`mean_p = sum_i(x_pi) / n_p`.

Preserve cell-bag offsets, sample indices and cardinalities so architecture, optimizer, masks, seed and training budget are unchanged. The initialization teacher and every later teacher refresh consume this collapsed pool. All other prepared inputs, including the response basis, memory coefficients, per-perturbation reliability, and graph features, stay unchanged. This intervention tests the additional benefit of teacher access to within-bag variation; other components still use information derived from single cells. It is not a test of an entirely pseudobulk preprocessing pipeline.

## Protocol

Use the same learned-G baseline with zero-locked process contribution as the prior retention study, not a new P7 configuration. Select only on the 82 inner FIT queries (min 8 passes, patience 5, max 32). Teacher initialization 25 epochs. Freeze the selected checkpoint before outer FIT scoring; the original TUNE and HOLD remain sealed. Evaluate the same 1,703 outer-FIT perturbations rotated over the three folds and report inner and outer Pearson-Δ together.

| Fold | Full development FIT | Published | Additional | Inner | Outer |
|---:|---:|---:|---:|---:|---:|
| 0 | 1053 | 443 | 610 | 82 | 568 |
| 1 | 1053 | 456 | 597 | 82 | 568 |
| 2 | 1054 | 461 | 593 | 82 | 567 |

The primary contrast is the interaction:

`(MIL_full - MIL_published) - (mean_full - mean_published)`.

Compute this on matched per-query, per-seed values; average over the 1,703 queries and three seeds. Report the paired perturbation-bootstrap interval, conditional on these fixed folds and seeds, with cohort-specific means and per-seed differences. The additional-only MIL result answers a separate question about generalization from the weaker population. Additional and published train counts differ, so their direct contrast is not a size-controlled reliability effect. The mean-only additional cell is intentionally deferred.

## Executable workflow and evidence

- `src/rico/experiments/teacher_cohort.py`: native development-bank and mean-cell preparation, then the same native training and independent scoring stages as the original retention study.
- `src/rico/experiments/teacher_cohort_summary.py`: authenticate all 45 matched observations (18 reused, 27 new) from native report and training-record evidence, aggregate the matched axes, and measure the five arm scores, two cohort gains, interaction and interval bounds as native VIPER metrics.
- `src/rico/experiments/teacher_cohort_figure.py`: resolve each plotted metric from its registered VIPER catalog citation, require exact agreement with the aggregate result, and issue SVG, PDF and PNG through a native diagnostic. No hard-coded experimental numbers in the figure.
- `tests/test_teacher_cohort.py`: membership isolation, mean substitution invariants, matched aggregation and citation-packet consistency.

On the verified VP workers after native input recovery and catalog synchronization, run the three arms per fold via `python -m rico.experiments.teacher_cohort --fold F --arm additional --source SOURCE --scores SCORES` and the same command with `--arm mean_published` or `--arm mean_full` (no parent SOURCE needed for the mean arms). Use the repository's locked runtime. Retain every terminal through VIPER before releasing workers. On the controller with the independently resolvable native terminals and compact score receipts, run `python -m rico.experiments.teacher_cohort_summary --scores SCORES --destination DESTINATION`; then `python -m rico.experiments.teacher_cohort_figure --run AGGREGATE_RUN --destination DESTINATION`. The figure stage requires actual catalog citations. An exported SVG can be rendered with Inkscape after its digest matches the native output.

## Status

Completed: all 27 new fits succeeded and produced native VIPER terminal records. The nine published-only historical control terminals were independently reverified. The nine full-cohort historical controls were matched to the authenticated prior aggregate, including the five terminals no longer independently discoverable. All 45 observations enter the aggregate with matched outer queries, source receipts, and frozen selection criteria. The original TUNE and HOLD were not accessed.

Preparation checks on a separate CPU workspace: 28 focused tests passed, one skipped; pinned Ruff 0.13.3 and Pyrefly 1.3.2 report no findings in the changed source and tests. Full active/archived Ruff findings remain 215/645 (exit 1 each). Full active/archived Pyrefly findings are 370/668 versus 393/668 on the unmodified commit in the same CPU validation environment (exit 1 each); normalized diagnostic comparison adds no findings. The full reports and scanned file lists are retained in the preparation workspace. These are software checks, not training or native scientific measurements.

Once the controller's native catalog is restored, run each mean arm's `--preflight --refs PATH` on the CPU. The resulting pointer receipts bind exact earlier preparation artifacts; pass the same `--refs PATH` to the corresponding GPU training run. This avoids re-verifying every historical model and searching the entire catalog independently on each GPU. The worker validates the immutable pointer's digest, size and scientific role before native execution.

## Recovery and launch (Dec. 26 UTC)

All seven historical source blobs and the three development-only selection receipts were verified, including byte-exact matches for the prior fold selection packets. The first three simultaneous Spot launches failed during SSH bootstrap (exit 255), before any experiment training; VP removed the allocated instances. Google Cloud rejected project-level SSH-metadata updates with HTTP 403, but instance-level metadata fallback succeeded. A single verbose provisioning retry completed with the locked VP runtime, so subsequent installations are staggered. Concurrent transfer is a plausible contributor, not an established root cause.

Five original full-control terminals are not independently discoverable in the refreshed catalog. The original fold preparation manifests remain resolvable for all three folds. The recovered native retention aggregate (01MANZ9E7VCAQ8EFJXP0JSFKKN; report SHA-256 d6159ee20e0eed65cd011bbc18aada7de89f838b98eb9dc647bf1be6dd7ce5d2) contains all 36 prior matched per-query rows. All nine full-control compact source receipts and every observation were independently checked against these exact native aggregate bytes. The new aggregate consumes that pinned native report and the authenticated compact full-control evidence, rather than falsely claiming unavailable full-run terminals have been reverified. Published-only controls and new runs still use exact native terminal artifacts.

For the mean-full arm on fold 1, the prior native masked-proxy run 01MANJH8Z28XXG1D78SSG9AV5E provides an authenticated initial-teacher witness. Its architecture, seed, exact fitted basis, preparation scope, initial teacher hash and predictor initialization match the earlier full control. Every prepared input is compared against its native initial-teacher input hash. This witness is used only to resolve the original prepared input bank and fixed identity features; its trained result, checkpoint and weighted-proxy score are not used as a control or initialization. The actual mean-full experiment freshly initializes and trains with the original objective.

No change to the scientific design or original outer/inner axes.

## Results

All values are Pearson-Δ. Outer means give equal weight to each of 1,703 held-out FIT perturbations across three seeds.

| Training cohort | Teacher | Inner | Outer | Published outer | Additional outer |
|---|---|---:|---:|---:|---:|

| Published 733 | Cell bag | 0.351954 | 0.352030 | 0.598653 | 0.165664 |
| All 1,703 | Cell bag | 0.372325 | 0.366933 | 0.606245 | 0.186092 |
| Additional 970 | Cell bag | 0.298628 | 0.294175 | 0.459744 | 0.169060 |
| Published 733 | Mean only | 0.351997 | 0.352113 | 0.598610 | 0.165843 |
| All 1,703 | Mean only | 0.371733 | 0.366764 | 0.606058 | 0.185937 |

| Contrast | Difference | Paired 95% interval |
|---|---:|---:|
| Added cohort, cell-bag teacher | +0.014904 | [+0.012684, +0.017183] |
| Added cohort, mean-only teacher | +0.014651 | [+0.012428, +0.016934] |
| Difference in cohort gains | +0.000253 | [-0.000206, +0.000707] |

The interaction is small and its interval crosses zero. Replacing each teacher cell bag with its mean retains 98.3% of the added-cohort gain. The interaction by seed is −0.000455, +0.000542, and +0.000671. Additional-only training carries useful information, but its overall outer score falls below the published-only and full-cohort controls. This comparison does not control for cohort size.

The experiment does not support a substantial benefit from within-perturbation variation in the teacher as the explanation for the additional 970 perturbations' gain. It does not remove single-cell state matching, response residual construction, or the fitted response basis. Those remain distinct mechanisms to investigate. The paired interval conditions on the fixed folds and seeds, not independent train/test datasets.

## Verified native aggregation and figure

- Aggregate: `01MARGT1AQB5WKDEBEG7S2RAAX` ([report](evidence/summary.json), [ten native citations](evidence/citations.json)).
- Citation-resolved figure: `01MARHG11YWXMS69ES6T71DX66` ([SVG](evidence/teacher_cohort.svg), [PDF](evidence/teacher_cohort.pdf), [PNG](evidence/teacher_cohort.png)).
- [Native artifact receipts](evidence/native-receipts.json), [remote artifact and terminal hashes](evidence/remote-proof.json), [27 new remote run checks](evidence/new-run-remote-proof.json), and [45 input source receipts](evidence/source-proof.json).

The direct attempt to revalidate all new producer closures on a GPU exhausted the process's file descriptors during native verification. It did not produce an aggregate. The successful native CPU recovery binds exact authenticated compact report and training-record bytes, the original immutable native selection receipts, and the pinned historical aggregate as declared inputs. Every new terminal, report, and training-record payload was independently recovered from remote storage and SHA-256 checked; each retained model object had its size and generation checked. This path did not independently revalidate the complete remote execution closure of every new checkpoint again. The input hashes and roles are checked inside the aggregation diagnostic. All 45 matched observations are verified against the frozen scientific protocol; this recovery requires no retraining.

The figure uses the actual ten catalog-resolved binary64 metrics from the verified aggregate, checked bit-for-bit against the native report before the citation export is consumed by the figure diagnostic. These are recorded native numerical measurements, not rational-expression certificates. Both aggregate and figure terminals verify through VIPER, and every delivered artifact's remote bytes match its native SHA-256.

For the compact recovery mode, run the summary with `--compact-inputs PATH`, referring to the authenticated 45-record packet, and use its resulting aggregate ID with the figure command above. No metric values are transcribed by hand.
