# Fresh staged response-training screen

All model weights began fresh; the teacher was trained from observed FIT cells inside this run. No historical predictor was loaded or supplied targets. Fixed upstream data/preprocessing remained unchanged.

| Metric | Best checkpoint | HOLD | TUNE |
|---|---|---:|---:|
| block | block_student8 | 0.577317735616 | 0.349073205208 |
| diagonal | diagonal_student8 | 0.577415005722 | 0.349100554854 |
| lowrank | lowrank_student8 | 0.577076628547 | 0.348503104932 |
| full | full_student8 | 0.575467506187 | 0.347995772577 |

The0.58 target was not reached. All best checkpoints were in the student-training stage before joint refinement; none should be described as a successful jointly optimized0.58 model. Later full-bank joint updates reduced HOLD further. All learned temperatures became sharper, motivating the [tempered follow-up](../direct_mil_fresh_tempered_protocol_2026-09-27.md).

Fresh teacher selected epoch15 using FIT-only leave-one-out coefficient correlation0.742878675461. All32checkpoints replayed exactly, maximum error0.0. Full recomputed teacher gradients matched ordinary backpropagation exactly in every tested architecture. All initial metric prediction functions were identical.

Source21984e91ed8b77922ecb080a65505daaa345f762; [run36367902168](https://github.com/pvd232/rico-rebuild/actions/runs/36367902168). Cloud receipt and all exact metrics/hashes are adjacent. Same adaptively used HOLD population, no ensemble, original pointer unchanged.
