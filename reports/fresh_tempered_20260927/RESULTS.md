# Fresh response temperature and metric-learning screen

Teacher/student/GNN/full metric were freshly trained from FIT responses. No previous predictor weights or outputs supplied supervision. Fixed biological inputs/preprocessing remained unchanged.

| Arm | Best checkpoint | HOLD | TUNE |
|---|---|---:|---:|
| diagonal_t012 | diagonal_t012_student16 | 0.579675322298 | 0.348511694156 |
| full_t012 | full_t012_student16 | 0.579686454896 | 0.348252003036 |
| full_t016 | full_t016_joint16 | 0.573903377015 | 0.343516624751 |
| full_t012_noise005 | full_t012_noise005_student16 | 0.579606053694 | 0.348287790245 |

The0.58 target remains unmet. Warmer initial temperature0.12 with slower metric learning improved performance substantially;0.16 was too warm in this screen. The best scores occurred around student epoch16. Joint steps after epoch20 did not recover that peak. These observations motivate the [narrow refinement](../direct_mil_fresh_narrow_protocol_2026-09-27.md), including an earlier joint transition and a second initialization.

All40checkpoints replayed exactly. Every tested joint loss and parameter gradient matched ordinary full backpropagation. Sourcef4bd7709ceba72860daf33ab0249332eb6793557; [run36368267550](https://github.com/pvd232/rico-rebuild/actions/runs/36368267550). All cloud artifacts verified; exact receipt, source inputs, hashes and curves are adjacent.

Same adaptively used HOLD population. No ensemble, original frozen pointer unchanged.
