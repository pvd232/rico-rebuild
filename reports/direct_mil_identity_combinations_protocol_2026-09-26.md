# Teacher descriptor combinations — September 26, 2026

Complete all 15 nonempty subsets of F=Family64, C=predicted Control64, P=PPI112, G=learned KNN–PPI–GNN/GenePT64. Reuse four completed single-block arms and C+P+G. Train the six pairs, three other triples and F+C+P+G: ten new teacher/student pairs.

Concatenate in canonical F,C,P,G order, omitting absent blocks. Apply the original identity MLP D→256→128 and add it to each response64 cell embedding before four-head attention. All-four input is 304D. Preserve per-block values/scales from the prior panel; no extra normalization or upstream training. Save exact block layouts and validate the descriptor archive against the hash recorded in the prior committed concat report.

Use seed123460, original teacher40-epoch budget with FIT LOO checkpoint selection, and fixed student16 epochs. All common initial weights, cell selection, batches, objectives, student176, Family64 scorer term, raw memory, decoder and control shift remain fixed. Retain every completed arm regardless of score. No new learning-rate, width, head-count or stopping search.

Retrain the baseline student and replay its teacher; require exact canonical score parity within existing tolerances. Verify all new teacher/student reloads. Reused checkpoints must match their saved hashes and have prior passing replay records; reused HOLD predictions are rescored and must match the previous published scores.

Freeze the all15 TUNE ranking before opening HOLD truth in this run. Report HOLD for every combination, 2,000-resample paired perturbation intervals, and marginal addition differences with the other blocks fixed. Previous HOLD results have already been seen. This is a follow-up screen; intervals do not cover seed or selection uncertainty. No candidate promotion.

Pre-execution review: dimensions are computed from saved widths; ordered block slices are recorded. All pairs/triples/all-four appear once; ten are new. Source labels and exact Family64/PPI features are asserted, and upstream dependency hashes checked. Reuse extracts only TUNE/metadata fields for selection. Training is the previously verified teacher/student implementation, with only identity input width changed. Existing graph and descriptor FIT/cross-fitting limitations persist; wider inputs add parameters. The PPI block has 112 coordinates versus 64 for each other block, without block reweighting.

Run on the existing mantra-rico-l4 Actions runner, numerical timeout420s and ten-minute job limit. Publish verified checkpoints and compact result artifacts.
