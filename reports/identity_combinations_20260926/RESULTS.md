# Four teacher identity descriptors: all combinations — September 26, 2026

Completed all 15 nonempty combinations: ten new fits plus five reused arms. F = Family64, C = predicted Control64, P = PPI112, G = learned KNN–PPI–GNN/GenePT64. Every arm uses response64 and four attention heads.

The TUNE-selected combination is **G**, with TUNE 0.350911 and HOLD 0.574026. Its HOLD change versus the baseline is -0.000726. The highest observed HOLD belongs to **F+C** at 0.577565; this is descriptive and was not used for selection.

All four concatenated give TUNE 0.348030 and HOLD 0.574750. Relative to the previous C+P+G model, adding Family64 changes TUNE by -0.001301 and HOLD by -0.001700.

**Full comparison**

Scores are canonical PearsonDelta; higher is better. All deltas below are relative to Family64 alone. Intervals are 95% paired perturbation-bootstrap intervals from 2,000 resamples over 273 HOLD perturbations.

| Blocks | Identity input D | TUNE PD | Δ TUNE | HOLD PD | Δ HOLD | HOLD Δ interval | Fit |
|---|---:|---:|---:|---:|---:|---|---|
| F | 64 | 0.347989 | +0.000000 | 0.574751 | +0.000000 | [+0.000000, +0.000000] | reused |
| C | 64 | 0.348987 | +0.000998 | 0.574246 | -0.000505 | [-0.003759, +0.002767] | reused |
| P | 112 | 0.348968 | +0.000980 | 0.573489 | -0.001262 | [-0.005780, +0.003216] | reused |
| G | 64 | 0.350911 | +0.002922 | 0.574026 | -0.000726 | [-0.004632, +0.003372] | reused |
| F+C | 128 | 0.349687 | +0.001698 | 0.577565 | +0.002814 | [+0.000028, +0.005836] | new |
| F+P | 176 | 0.347508 | -0.000480 | 0.572099 | -0.002652 | [-0.006363, +0.000899] | new |
| F+G | 128 | 0.350012 | +0.002024 | 0.577114 | +0.002363 | [-0.000749, +0.005535] | new |
| C+P | 176 | 0.348709 | +0.000720 | 0.572574 | -0.002177 | [-0.006706, +0.002668] | new |
| C+G | 128 | 0.350335 | +0.002347 | 0.574770 | +0.000018 | [-0.003548, +0.003612] | new |
| P+G | 176 | 0.350386 | +0.002397 | 0.573421 | -0.001331 | [-0.005487, +0.002968] | new |
| F+C+P | 240 | 0.349430 | +0.001441 | 0.572425 | -0.002326 | [-0.006493, +0.002028] | new |
| F+C+G | 192 | 0.349740 | +0.001752 | 0.574796 | +0.000045 | [-0.002895, +0.003168] | new |
| F+P+G | 240 | 0.349734 | +0.001746 | 0.574265 | -0.000486 | [-0.004662, +0.003956] | new |
| C+P+G | 240 | 0.349331 | +0.001342 | 0.576450 | +0.001698 | [-0.002078, +0.005626] | reused |
| F+C+P+G | 304 | 0.348030 | +0.000041 | 0.574750 | -0.000001 | [-0.004108, +0.004174] | new |

The five reused arms are F, C, P, G, and C+P+G. Their checkpoint hashes and prior replay checks were verified, and their HOLD predictions were rescored to reproduce the published numbers. The baseline student was retrained in this run as a numerical parity check.


In this seed, adding the separate PPI112 block lowered TUNE in all seven matched additions and lowered HOLD in six of seven. The exception was C+G→C+P+G, which increased HOLD by 0.001680 while reducing TUNE. This pattern is specific to the frozen PPI112 teacher-conditioning input and this initialization; the graph descriptor and student still use PPI information.

Family64+Control64 had the highest observed HOLD (0.577565, +0.002814), followed by Family64+graph/GenePT (0.577114, +0.002363). The former has a nominal perturbation-bootstrap interval [0.000028, 0.005836], but it is one of 15 inspected combinations in one seed, with no multiple-comparison correction. It is a follow-up candidate, not a confirmed generalization gain.

**Adding the fourth descriptor**

Each row below compares a three-block model with all four, holding the other blocks fixed. Differences include the extra input weights introduced by the added block, and therefore do not isolate information content from capacity.

| Added block | Starting combination | Δ TUNE | Δ HOLD | 95% paired HOLD Δ interval |
|---|---|---:|---:|---|
| G | F+C+P | -0.001400 | +0.002325 | [-0.001057, +0.006002] |
| P | F+C+G | -0.001710 | -0.000046 | [-0.003700, +0.003827] |
| C | F+P+G | -0.001704 | +0.000485 | [-0.002331, +0.003438] |
| F | C+P+G | -0.001301 | -0.001700 | [-0.004230, +0.001042] |

All other matched addition comparisons are retained in [marginal_differences.json](marginal_differences.json).

**Design and limits**

For each subset, concatenate its frozen descriptors in F,C,P,G order, omitting absent blocks, then use the identity MLP D→256→128. Add its 128D output to each response cell's unchanged 64→256→128 embedding before four-head self-attention. The all-four input has 304 coordinates. Control64 and graph64 keep their prior FIT column standardization; Family64 and PPI112 keep their original scaling. No additional block normalization or upstream retraining was introduced.

Every teacher uses seed123460, the original 40-epoch budget, and the original FIT leave-one-out checkpoint selection. Every student trains for exactly 16 epochs. All common initial weights, batches, objectives, selected response cells, student176 descriptors, final Family64 cosine, raw FIT memory, gene decoder and control shift remain fixed. The identity input width changes model capacity: total teacher parameters are 269,778 + (D−64)×256.

The ranking of all 15 combinations on TUNE was recorded before this run opened HOLD truth. Earlier HOLD results had already been seen, so this is a follow-up screen rather than an untouched confirmatory holdout. Bootstrap intervals cover perturbations conditional on one seed; they do not cover training-seed variation or repeated selection. Frozen upstream descriptors retain the prior FIT/cross-fitting limitations. No production checkpoint was promoted.

**Verification and records**

Canonical baseline TUNE 0.347988725551 and HOLD 0.574751385139 reproduced. Maximum teacher/student key, query, coefficient and gene-prediction replay error: 0.0. All reused HOLD scores match their source runs.

- [Results at full precision](results.json), [TUNE selection receipt](tune_freeze.json), [verification](runner_verification.json).
- [Block layouts and descriptor hash](descriptor_manifest.json), [reuse receipts](reuse_receipts.json).
- [Predeclared protocol](../direct_mil_identity_combinations_protocol_2026-09-26.md).
- [Implementation](../../src/rico/experiments/direct_mil_identity_combinations.py).
- [GitHub run 36280189672](https://github.com/pvd232/rico-rebuild/actions/runs/36280189672), executed on mantra-rico-l4.
- Executed source commit: 6d1143947b4a672c28ffe3a5eae1ce067e369eb5.
- ViperCloud revision: ebd3d5bba5c126839252a22f1721dfb86d2abcab1b470ec13da374cffb81db52.
- Cloud prefix: experiments/direct_mil_identity_combinations/36280189672-1/.
- Verified cloud archive: 154 files, 416,354,606 bytes; [receipt](cloud_results.ref.json).
- TUNE-selected student: experiments/direct_mil_identity_combinations/36280189672-1/heads4_combo_g/student.pt.
- TUNE-selected student SHA256: b92e4e846a1bef5e810fbac5b44f3cf974b819a00fcbdb4c983e1aa2b82547ad.
