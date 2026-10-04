# Authorized pass-eight HOLD diagnostic

On 1 October 2026 at 08:57:48 UTC, the user explicitly requested: "measure hold".

This changes the earlier plan to defer HOLD evaluation until the pass-sixteen selection and final checkpoint freeze. The diagnostic evaluates all thirteen existing pass-eight checkpoints. It performs zero additional training updates, changes no inputs or hyperparameters, and selects no architecture. HOLD remains a previously used development benchmark.

The prediction process loads the shared GPU environment once and retains the original HOLD-outcome file guard. It verifies each checkpoint against the published pass-eight SHA256, reproduces its stored TUNE predictions and score, produces HOLD predictions from eligible inputs, and seals all prediction files before outcomes are opened. A separate, explicitly authorized scoring process verifies the pinned HOLD truth hash and identity axis, applies the existing Pearson Delta scorer, and checks CPU metric parity against the saved TUNE identity scores. All checkpoint files and model states must remain unchanged.

Report all thirteen scores and predetermined paired contrasts, including correct versus rewired programs, program value over the matched context baseline, rank, sharing, propagation, multiple fields, hierarchical readout and regulatory context. Paired intervals are descriptive, pointwise 95% identity bootstrap intervals with 5,000 draws and no multiplicity correction.

This authorization is for evaluation. Training and the broader follow-through automation remain paused.
