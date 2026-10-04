# Family64 replacement — measured results

All architecture choices used TUNE only. HOLD below is descriptive development evidence.
The final selected-package and clean-baseline runs passed independent VIPER confirmation.
Family64 paths were replaced in the biological candidate; remaining prepared dependencies are documented in FAMILY_METHODS.md.

| Arm | TUNE PD | HOLD PD | Selected pass | Completed passes | Termination |
|---|---:|---:|---:|---:|---|
| F64_prepared | 0.664080647 | 0.620748044 | 6 | 9 | tune_plateau |
| F64_biological | 0.652317214 | 0.602757107 | 5 | 8 | tune_plateau |
| F64_shuffled | 0.644275825 | 0.594553491 | 5 | 8 | tune_plateau |

Frozen architecture: `{"ag_context": "affine"}`.

Budgets ending at pass 32 are exhausted budgets; they are not evidence of convergence. Paired TUNE intervals and every selection decision are retained in decisions.json. Prepared response basis, Interaction112 and graph assets remain dependencies.
