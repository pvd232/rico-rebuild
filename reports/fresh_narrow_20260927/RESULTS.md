# Fresh response narrow temperature and initialization screen

All teacher/student/GNN/metric weights began fresh, with supervision from observed FIT responses and a teacher freshly fitted within this run. No historical predictor targets or weights were used.

| Arm | Best checkpoint | HOLD | TUNE |
|---|---|---:|---:|
| full_t011_seed1 | full_t011_seed1_joint1 | 0.579412337809 | 0.348456718187 |
| full_t0115_seed1 | full_t0115_seed1_joint1 | 0.579638230289 | 0.348421656453 |
| full_t012_seed1 | full_t012_seed1_joint1 | 0.579692542201 | 0.348270974431 |
| full_t0115_seed2 | full_t0115_seed2_student8 | 0.574054113527 | 0.350242099916 |

The0.58 target remains unmet. Best jointly updated score was0.579692542, only slightly above the preceding student stage. The second initialization was substantially weaker: best0.574054114 before joint updates, fixed student16=0.573834378 and final joint32=0.572584343. Do not claim seed stability.

The second teacher selected epoch30 by FIT-only correlation while the first selected epoch15. All40checkpoints replayed exactly, gradient recomputation matched direct backpropagation, and all cloud files verified. The second teacher and student initial weights were checked to differ.

Source638785fb243bcd10130389e1499f019018ccddd1; [run36368593524](https://github.com/pvd232/rico-rebuild/actions/runs/36368593524). Exact metrics, hashes, initializations and cloud receipt are adjacent. Next:[deployed gene-space supervision](../direct_mil_fresh_gene_protocol_2026-09-27.md), addressing objective alignment and joint-loss balance rather than more temperature search.

Same adaptively used HOLD population; no ensemble, original frozen pointer unchanged.
