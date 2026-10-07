# Restricted Family64+Control64 FiLM: small HOLD gain, lower TUNE

**Latest decision:** the user subsequently restored and froze full240 FiLM.
[Authoritative final baseline](FULL240_FINAL_BASELINE_LOCK.md).
Earlier decisions below are preserved as history.

**Subsequent user decision (2026-09-29):** restricted FiLM is now the frozen
baseline by explicit instruction, overriding the original near-tie rule.
[Baseline lock and explanation of the previous three-seed mean](RESTRICTED_FILM_BASELINE_LOCK.md).
The original experiment selection below is preserved as history.

Restricting the teacher's multiplicative FiLM input to Family64+Control64
achieves canonical HOLD0.590306112, an increase of0.000163984. TUNE declines by
0.000461492. This is outside the declared0.00001 near-tie band, so the recorded
selection retains the existing full240-FiLM baseline. The higher-HOLD restricted
candidate is retained separately. Neither reaches the0.595 target.

| Teacher FiLM multiplier input | TUNE PD | HOLD PD |
|---|---:|---:|
| Full240: Family64+interaction112+Control64, frozen baseline |0.366626606|0.590142128|
| Restricted128: Family64+Control64 |0.366165114|0.590306112|
| Restricted minus baseline |−0.000461492|+0.000163984|

The user explicitly authorized HOLD-informed selection when TUNE is nearly
tied. Before execution, this run declared eligibility within0.00001 absolute
TUNE PD of the maximum, followed by highest HOLD among eligible candidates.
Only the existing baseline is eligible here. The higher-HOLD result is reported
and archived without hiding it or presenting this development comparison as an
independent test. The original frozen receipt and go-forward pointer remain
unchanged. [Protocol](FILM_BOUNDARY_PROTOCOL.md).

## Matched implementation

Exactly one new teacher25 and one new student16 were trained with teacher/student
seed123460. The multiplicative gamma changes from Linear240-to128 to
Linear128-to128 on concat(identity[:64],identity[176:240]). The full240 additive
pathway retains interaction112 and Control64. Gamma remains zero initialized;
no additional beta pathway was added. All FIT teacher outputs and shared
initial tensors match the original initialization exactly. A nonzero-gamma
mutation check establishes that interaction112 cannot affect modulation, while
loss gradients still reach additive interaction/control and gamma Family/Control.

Cell64, cap192, normalization, populations, gene/perturbation ordering,
response210, SVD128 anchor,25-epoch budget and original fade-to0.1-by15 schedule
are unchanged. The new teacher is then frozen. Student C304, all176 biological
inputs, graph/GenePT, donor hiding, VarPro, optimizer rates/schedule and raw
alignment are unchanged. Output gain1 and shift ridge10000 remain fixed.

## Gradients, magnitudes and teacher transfer

The restricted teacher's keys have mean cosine0.978872 to the original keys
(minimum0.814924). On the common fixed FIT64 diagnostic, coefficient MSE changes
0.591048→0.597422, gene MSE0.00168474→0.00166292, retrieval coefficient MSE
0.950676→0.951088. These are probe losses, not full-FIT averages.
Whole-FIT anchor cosine changes0.584769→0.569937.

| Diagnostic | Full240 | Restricted128 |
|---|---:|---:|
| Teacher gamma RMS |0.444970|0.348583|
| Teacher additive pathway RMS |0.214997|0.215960|
| Teacher additive interaction gradient RMS, total loss |0.000340620|0.000342107|
| Teacher additive interaction gradient / parameter norm |0.0190983|0.0183558|
| Student learned Family/interaction amplitude ratio |8.07147|8.05657|
| Student scorer input gradient RMS: interaction |2.413e-7|2.472e-7|
| Student shared-metric condition number |2.43421|2.53431|

Interaction information and gradients remain present. The reduction is specific
to the teacher's multiplicative path. Student balance and gradient magnitudes
are very similar. No teacher or student step clipped; maximum preclip norms
are1.00941 and0.64001, respectively, versus threshold5. Per-loss gradients,
parameter-relative norms, conditioning blocks and student optimizer updates
are saved for the declared checkpoints/epochs.

## Error profile

141 of273 HOLD perturbations improve and132 worsen. Median change is only
0.00001572. The five largest gains contribute0.00035592 to aggregate PD; the
remaining268 contribute−0.00019193. The descriptive paired normal95 interval
for mean change is[−0.00039268,+0.00072065], not adjusted for adaptive development.
ZCRB1, E4F1, ANKRD11, CXXC1 and VPS54 have the largest gains; all regressions
are retained in the per-perturbation archive.

| FIT-defined response-magnitude band | HOLD n | HOLD PD change |
|---|---:|---:|
| Q1, weakest |11|+0.00126771|
| Q2 |32|+0.00082957|
| Q3 |51|+0.00068663|
| Q4 |84|−0.00010095|
| Q5, strongest |95|−0.00023433|

The descriptive pattern favors weaker/mid-magnitude responses, with slight
losses in stronger bands. All five band intervals include zero. No HGNC group
with at least10 HOLD perturbations has a descriptive paired95 interval that
excludes zero. This is one matched teacher/student seed, not a confirmed
biological-family effect or a broadly established improvement.

## Provenance

[Run36556922999](https://github.com/pvd232/rico-rebuild/actions/runs/36556922999),
source `96f55768a154ffc362557a9e09187e00c2633fca`, completed on L4. A separate
process reloaded the new teacher and reproduced its keys exactly, and replayed
both student checkpoints with maximum prediction error0. Source hashes,
conditioning boundaries and the user-authorized selection rule were verified.

Viper snapshot `eba93d1dfb868249c876d945ec4cfb52cccf5486e9225587b712f587f66c7788`:
47 files,98338115 bytes, all cloud files verified. Prefix
`experiments/direct_mil_press_graph/36556922999/`.
[Candidate and selection receipt](../../../archive/configs/direct_mil_film_boundary_candidate_2026-09-29.json),
[raw gradients and replay receipts](../../../archive/reports/direct_mil_integration_staged/runs/36556922999),
[per-perturbation and biological-family errors](../../../archive/reports/direct_mil_integration_staged/runs/36556922999/error_profiles.zip).

This closes the restricted-FiLM implementation test for the canonical seed.
It does not recover the remaining0.004694 HOLD distance to0.595. Individual
Control64/no-FiLM and constant-versus-fading/no-anchor factors remain separate,
unmeasured comparisons; no additional run was launched in this experiment.
