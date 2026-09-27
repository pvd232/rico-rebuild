# F+C shift/graph screen and seed confirmation — 2026-09-26

## Authorized comparison

Canonical seed 123460: replay F+C with original 176D Family64+PPI112 student and F+C with original spectral G64 appended (240D student). For each, compare gene-shift ridge penalties 1000 and 10000. The four scores reuse saved MIL predictions; no canonical MIL retraining.

Preserve the frozen cluster predictor, cluster decoder, response geometry, Family64/PPI112 inputs, cell bags, response64, four attention heads, one student query, aligned loss/retrieval, FIT donor memory, and original current-treated/current-controls scoring population. This is not the alternate historical-treated/current-controls population from the gap investigation.

## Shift fitting

Use the exact existing shift regression: observed FIT control20 coefficients to existing FIT gene-shift targets, with an unpenalized intercept. Inference uses existing predicted cluster probabilities times the frozen cluster decoder. Only the ridge penalty changes. The control predictor is not fitted or replaced. Penalty selection uses total prediction TUNE Pearson delta.

The stored beta matrices must reproduce the existing ridge routine. Penalty 1000 must reproduce original shift predictions. Reconstruct gene predictions directly from the saved response coefficients plus the new shift, avoiding subtract/add roundoff.

## Confirmation and freeze

1. Rank the four canonical arms by TUNE; exact ties prefer the earlier simpler configuration.
2. Compare that winner with plain F+C at penalty 1000 using seeds 123460, 123461, 123462.
3. Reuse canonical checkpoints. Train two new F+C teachers (40 epochs, original FIT LOO checkpoint selection) and their students (16 epochs); train graph students only if the screened winner uses G. Paired arms share teacher keys and use matched student initializations/batch order.
4. Promote the candidate only if mean TUNE improves and it wins TUNE in at least two of three paired seeds. Otherwise retain plain F+C with penalty 1000.
5. Freeze canonical seed 123460, never the best-scoring seed. After the final TUNE decision, report every HOLD, mean and sample SD, paired seed effects and a descriptive crossed seed/perturbation bootstrap interval.
6. Run a separate process that reloads all teacher/student weights and shift coefficients, reconstructs predictions, and requires maximum error <=1e-6. Cached canonical TUNE/HOLD must match within 2e-6.
7. Save all checkpoints, predictions, learned graph states when applicable, shift matrices, hashes and source in a verified ViperCloud snapshot. Pin a new experimental candidate config without changing the historical original candidate.

F+C itself was selected after prior HOLD inspection. HOLD remains an exploratory development set. Three seeds vary teacher/student training only; frozen upstream representations, cell sampling and splits are unchanged.

## Implementation review

- Seed setting updates the teacher, plain student and graph constructor's shared seed sources together; both teacher initialization and shuffled batches vary across new seeds.
- Frozen F+C inputs are independently reconstructed from unchanged Family64 and FIT-standardized predicted Control64, then checked exactly against the earlier saved arrays.
- Original spectral graph tensors are SHA256-pinned; no unified-PPI G enters this experiment.
- Canonical cached models are hash-checked and replayed; both original HOLD scores are checked.
- Shift fits access FIT targets only. New HOLD scoring follows the final saved TUNE decision; previously known HOLD reference metrics are only replay gates.
- Shift fitting is shared across seeds because its upstream inputs are fixed. Seed-dependent coefficient predictions are independently scored with the same saved shifts.
- Confirmation evaluates only baseline and canonical screen winner, limiting new fits to two teachers and two or four students.
- Prediction reconstruction uses the same coefficient decoder and summation as inference. Separate-process replay covers the whole teacher/student/readout chain.
