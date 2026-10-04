# GO and gene-family graph addback — 2026-10-04

Both matched seed-123464 fits completed in parallel on the two L4s. Each selected pass 6 and stopped after 9 passes through TUNE patience. TUNE and selected-checkpoint diagnostic HOLD were printed after 270–272 seconds, before any artifact uploads. Both complete artifact sets were then uploaded and verified. Source commit: 0572db50c8f3da38b9958fe3240fdab0dacc6841.

| Arm | TUNE Pearson Delta | HOLD Pearson Delta |
|---|---:|---:|
| Promoted CORUM direct-student removal baseline | 0.664603656 | 0.621092629 |
| Additional GO direct-student removal | 0.665657707 | 0.620581997 |
| GO removed from student, added to heterograph | 0.665538395 | 0.620589254 |
| Additional gene-family direct-student removal | 0.658569521 | 0.609412688 |
| Gene-family removed from student, added to heterograph | 0.658856675 | 0.609297525 |

Against matched removal-only references, GO graph addback changed TUNE by −0.000119312 (paired perturbation bootstrap 95% CI [−0.000340543, +0.000042973]) and HOLD by +0.000007257 (CI [−0.000066348, +0.000081243]). Gene-family graph addback changed TUNE by +0.000287154 (CI [−0.000035159, +0.000628215]) and HOLD by −0.000115164 (CI [−0.000312388, +0.000075036]). This graph route did not recover the lost gene-family performance. Neither addback passed the established TUNE improvement criterion. The promoted baseline remains unchanged; HOLD did not determine selection or stopping.

All 34 teacher epochs matched each corresponding reference exactly. Full-data CUDA checks passed common-parameter and initial-prediction equality, nonzero annotation gradients and updates, fixed response basis and strict model replay. GO has 5,628 terms / 2,036 covered genes; gene-family has 676 groups / 1,787 covered genes.

These are conditional single-seed results. Authenticated raw UniProt/HGNC memberships differ from the prepared direct-student feature representation, so this tests routing plus representation. See ANNOTATION_TRANSFER_METHODS.md. Numerical training used the same domain implementation and canonical metric directly, with ViperCloud publication afterward; native VIPER stage verification and independent confirmation were not run.

Detailed scores, paired comparisons, progress, preparation, CUDA gates, runtime provenance, training histories and cloud receipts are in archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/{go,gene_family}_graph_transfer_20261004_s123464/. Model, final optimizer/teacher snapshots, all inputs and predictions are referenced by cloud_refs.json and publication.json. The workflow also retains score receipts and console logs as Actions artifacts.

[Parallel Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/37172273310)
