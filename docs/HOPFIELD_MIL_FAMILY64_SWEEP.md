# MIL Family64 transfer: local Hopfield sweep

Hypothesis: the transferred annotation representation changes the useful attention temperature or optimization rate. Family64 values remain the exact MIL export at scale 1.0. Seed 123457, 180 updates, weight decay 0.001, architecture, response teacher, donor keys, and control shifts remain fixed.

Candidates are declared before execution: reference temperature 0.065 / learning rate 0.0002; temperatures 0.045 and 0.085; learning rates 0.0001 and 0.0004. Each candidate changes one factor. TUNE selects checkpoints/readout and the final configuration. HOLD is reported for every candidate as requested and never enters selection.

## Implementation review

The diagnostic calls the existing production calibrate_loss and fit_encoder functions without modifying either. Verified upstream MIL-transfer artifacts are loaded once and their exact file-byte hashes are recorded. FIT gradient calibration is recomputed for every candidate, including temperature changes. The production function resets the model seed per candidate. The reference must reproduce both existing scores to 1e-10 before the sweep proceeds. HOLD labels are opened after checkpoint selection and enter the reporting function only.

Checkpoints, predictions, selected policies, loss weights, and elapsed seconds are saved per candidate. This fast resident sweep is a diagnostic execution; it does not claim native per-candidate Viper stage execution. The original transferred input artifacts retain their native Viper lineage. Final selection uses TUNE regardless of reported HOLD scores.

## Ridge extension

Two additional candidates refit the exact modern MIL 6,757-column annotation
design with ridge penalties 25,000 and 400,000 (reference 100,000). Both retain
temperature 0.065, learning rate 0.0002, and Family64 output scale 1.0.
The production fit_grouped implementation fits column scaling, coefficients,
and output scaling on FIT. Its reference reconstruction must match both the
stored MIL Family64 and all aligned Hopfield family tensors exactly.
The canonical alignment function validates identical FIT membership.
This extends the declared sweep after the temperature/rate results; final
selection remains maximum TUNE across every candidate. HOLD is reported for all.

## Conditional combination sweep

Quarter-strength ridge gave the highest TUNE score in the initial six changes.
Three combinations retain that ridge penalty and test temperatures 0.045/0.085
or learning rate 0.0001. These combinations follow the TUNE-selected ridge result.
The exact-transfer reference, all individual changes, and these combinations
remain eligible under the same maximum-TUNE rule.
