# F+C graph topology and per-cell control input — September 26, 2026

The PPI112 graph reached HOLD 0.578896, up 0.001331 from the F+C baseline. The matched graph using the original spectral-PPI topology reached 0.579177, up 0.001612. Substituting PPI112 therefore improved TUNE relative to the spectral graph but did not improve HOLD over it. Both graph variants lowered TUNE relative to the plain F+C baseline.

Using only the cell's control-program state lowered HOLD to 0.570189 (−0.007377). Concatenating it with response64 reached 0.575831 (−0.001734). The F+C baseline remains the TUNE-selected arm in this panel.

| Arm | TUNE PD | Δ TUNE vs F+C | HOLD PD | Δ HOLD vs F+C | 95% paired HOLD Δ interval |
|---|---:|---:|---:|---:|---|
| F+C baseline | 0.349687 | +0.000000 | 0.577565 | +0.000000 | [+0.000000, +0.000000] |
| F+C teacher + original spectral-PPI G student | 0.348077 | -0.001610 | 0.579177 | +0.001612 | [-0.000934, +0.004467] |
| F+C teacher + PPI112-based G student | 0.348803 | -0.000884 | 0.578896 | +0.001331 | [-0.001324, +0.004122] |
| F+C teacher, control20 cell input | 0.345965 | -0.003722 | 0.570189 | -0.007377 | [-0.010928, -0.003969] |
| F+C teacher, response64 + control20 cell input | 0.349191 | -0.000496 | 0.575831 | -0.001734 | [-0.004761, +0.001296] |

**What was changed in G**

F+C remains the teacher's perturbation identity: Family64 concatenated with Control64, then 128→256→128 and added to each response-cell embedding. G is attached to the student as a 64D graph representation, taking its input from 176D to 240D. This is the location where G was originally learned. This panel does not add G to the F+C teacher identity.

The original G uses cosine neighbors from the spectral-PPI embedding. The alternative uses the exact frozen PPI112 block from the student descriptor, constructed from the corrected PPI-union projection. Its split rows are mapped into the same gene catalog. Both use top 4 PPI neighbors, positive cosine weights raised to 0.35, two message steps, Family64 KNN16 seeds, and GenePT features at unknown nodes.

Both graph students were trained from identical initial states for 16 epochs, using frozen F+C teacher keys and the current aligned loss/scorer. The original 176D student weights are preserved initially, and the appended graph input starts with zero weights; the initial output difference from the original student was only 8.94e-8. The spectral comparator uses the same updated training schedule as the PPI112 arm, rather than reusing the older eight-epoch graph checkpoint.

Direct PPI112-versus-spectral comparison: Δ TUNE +0.000725; Δ HOLD -0.000282, paired 95% interval [-0.001177, +0.000582]. This does not establish a reliable topology advantage.

The topology change is substantial: mean shared PPI neighbors out of 4 were 1.337 on FIT, 1.232 on TUNE and 1.597 on HOLD. Only about 4.4% of HOLD roots kept the identical neighbor set. PPI112 eliminated the original six FIT/one TUNE roots with no positive edge weight. Both constructions exclude each FIT root's response throughout its ego graph and all KNN seeds, and use no observed TUNE/HOLD response seeds.

**What was changed in the cell encoder**

The per-cell input is the existing 20D nonnegative control-program projection computed from each observed FIT cell's expression. It is the same state used for matched-control transport. This differs from the perturbation-level Control64 distribution in the teacher identity. The experiment uses the frozen 1500-iteration state and does not train a new per-cell predictor.

All 169,637 selected cells were joined by unique cell ID, checked for matching perturbation and FIT labels, and sampled with the exact baseline maximum 192-cell rule and padding masks. New control coordinates use column means/std over these selected FIT cells only.

The replacement arm uses 20→256→128 for the cell encoder. The concatenation arm uses (response64,control20)→256→128, an 84D input. The latter retains the original response scaling. Both retain F+C identity, four-head attention and the original student176, without graph augmentation.

| Cell input | Teacher FIT LOO correlation | Selected teacher epoch | Teacher parameters |
|---|---:|---:|---:|
| F+C baseline | 0.739937 | 15 | 286,162 |
| F+C teacher, control20 cell input | 0.715771 | 10 | 274,898 |
| F+C teacher, response64 + control20 cell input | 0.741405 | 25 | 291,282 |

Adding control20 raised the teacher's FIT LOO score while lowering downstream HOLD. The control-only arm lowered both. These results do not support replacing response64 with this control state.

The frozen control projection's metadata reports converged=False after 1500 iterations, maximum update 0.0005836, and maximum KKT violation 0.0061455. These are tests of this existing artifact; they do not rule out a different or more accurate control-state estimator.

**Matching, verification and limits**

Seed 123460, original 40-epoch teacher budget/FIT-LOO selection, fixed 16 student epochs, existing FIT-only response cells, raw memory, decoder, control shift and aligned retrieval scorer were held fixed. Graph and cell-input changes were tested separately. Changed cell-input layers use separate fixed initialization while preserving all common weights and biases.

The F+C teacher replayed exactly, and its retrained student reproduced TUNE 0.34968700789299684 / HOLD 0.5775650573789615. The original graph topology and donor arrays reproduced exactly. All saved teacher/student checkpoint predictions reloaded with zero difference. Control-state typed coefficient digests matched the residual-construction metadata.

TUNE selection was recorded before this run opened HOLD truth. Previous HOLD scores had already been seen. Intervals use 2,000 paired perturbation resamples, not training-seed or model-selection uncertainty. Both graph gains are exploratory single-seed HOLD observations, with lower TUNE; no production candidate was promoted. Upstream FIT/cross-fitting limitations persist.

The run completed in 1m45s including publication. Saved learned_graph64.npz files retain the actual learned G states for FIT/TUNE/HOLD for both graph variants. Graph tensors, topology/donor arrays, all checkpoints and predictions, and cell-control arrays/transforms/row maps are preserved.

- [Full precision results](results.json), [selection receipt](tune_freeze.json), [verification](runner_verification.json).
- [Graph topology comparison](graph_topology_comparison.json), [cell-input lineage](cell_input_diagnostics.json).
- [Predeclared protocol](../direct_mil_fc_graph_cell_protocol_2026-09-26.md).
- [Implementation](../../src/rico/experiments/direct_mil_fc_graph_cell_ablation.py).
- [GitHub run 36281523593](https://github.com/pvd232/rico-rebuild/actions/runs/36281523593), mantra-rico-l4.
- Executed source commit: 7babc7a0a9b30f0f1f5f30484e8e7bbf57b0a6f0.
- ViperCloud revision: 25a7230a9c1a49c4e5ec5ffc995d9d1543da4662f21f264260c78bb1bf04855f.
- Cloud prefix: experiments/direct_mil_fc_graph_cell_ablation/36281523593-1/.
- Verified archive: 86 files / 205,905,873 bytes; [cloud receipt](cloud_results.ref.json).
