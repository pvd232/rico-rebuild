# Clean architecture suite — measured results

All architecture choices used TUNE only. HOLD below is descriptive development evidence.
The final selected-package and clean-baseline runs passed independent VIPER confirmation.
Family64 replacement is still a separate pending study; this report covers steps 2–7 and the contribution factorial.

| Arm | TUNE PD | HOLD PD | Selected pass | Completed passes | Termination |
|---|---:|---:|---:|---:|---|
| S2_scalar | 0.662048403 | 0.621904728 | 8 | 32 | budget_exhausted |
| S2_eight | 0.662113521 | 0.621792563 | 8 | 32 | budget_exhausted |
| S2_full32 | 0.661900889 | 0.621448483 | 8 | 32 | budget_exhausted |
| S3_affine | 0.663436818 | 0.622244204 | 8 | 32 | budget_exhausted |
| S3_context_off | 0.661893322 | 0.621856681 | 8 | 32 | budget_exhausted |
| S2_scalar_s123461 | 0.663335281 | 0.621736506 | 6 | 32 | budget_exhausted |
| S3_affine_s123461 | 0.663829935 | 0.622333718 | 6 | 32 | budget_exhausted |
| S4_loading_zero | 0.663330744 | 0.622245249 | 8 | 16 | tune_plateau |
| S4_loading_real | 0.663478944 | 0.622312465 | 8 | 16 | tune_plateau |
| S4_loading_shuffled | 0.663402050 | 0.622275653 | 8 | 11 | tune_plateau |
| S5_evidence_fallback | 0.663274085 | 0.622498425 | 8 | 11 | tune_plateau |
| S6_propagation12 | 0.663418545 | 0.622297351 | 8 | 11 | tune_plateau |
| S7_clean | 0.661966651 | 0.618954240 | 5 | 8 | tune_plateau |
| S7_combined | 0.662542769 | 0.620021112 | 5 | 8 | tune_plateau |
| S7_clean_s123461 | 0.663335281 | 0.621736506 | 6 | 9 | tune_plateau |
| S7_combined_s123461 | 0.663829935 | 0.622333718 | 6 | 9 | tune_plateau |
| S8_full | 0.661718349 | 0.621246985 | 5 | 8 | tune_plateau |
| S8_no_graph | 0.661745880 | 0.618973265 | 10 | 13 | tune_plateau |
| S8_no_process | 0.660994690 | 0.620927770 | 6 | 9 | tune_plateau |
| S8_neither | 0.661365150 | 0.619496486 | 13 | 13 | tune_plateau |

Frozen architecture: `{"ag_context": "affine"}`.

Budgets ending at pass 32 are exhausted budgets; they are not evidence of convergence. Paired TUNE intervals and every selection decision are retained in decisions.json. Prepared response basis, Interaction112 and graph assets remain dependencies.

The graph/process factorial reports paired main effects and interaction in factorial_contrasts.json. Positive interaction means the joint effect exceeds the sum of the two isolated effects on the PD scale. These contrasts are descriptive and do not change the frozen architecture.
