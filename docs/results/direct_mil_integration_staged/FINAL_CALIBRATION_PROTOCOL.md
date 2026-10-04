# Final tweak: relative response/control-shift calibration

The user requested an audit of remaining gaps and specified this is the last
tweak. All intended neural mechanisms are implemented. Integration choices
remain unoptimized: H176->64 learns at3x the student rate while W uses0.03x;
the new teacher uses B's15 epochs rather than A's25. These are explicit choices,
not demonstrated bugs. We do not open additional architecture/training sweeps.

The untested final readout lever is response gain: the transferred package kept
A's gain1 while B used1.1. Because predictions sum response and control shift,
relative scaling can change Pearson Delta even though overall scaling cannot.
This test holds the ridge10000 shift and all upstream tensors fixed.

Predeclare gains0.8,0.9,1.0,1.1,1.2. Apply the same grid to the aligned baseline16
and the already saved graph-package16/32 checkpoints. Select gains and then the
package checkpoint by TUNE PD only; tie-break toward gain1 then earlier epoch.
Freeze this selection and its HOLD predictions before reading HOLD truth.
Report the entire grid without using HOLD to reselect. Compare against the
equally calibrated baseline, not only its old uncalibrated score.

Reuse verified outputs of training36539353635 / recovery36539661901, Viper
revisiond142c7ffd42023d5df73ca3dc6c493c3a6aa74e6680983cc45e5604ed4aecd7f.
No retraining, teacher change, control-shift ridge fit, ensemble, population
change, adaptive grid extension or further experiment follows this tweak.
Gain1 must reconstruct every saved prediction exactly. A fresh process verifies
selected predictions, all15 scores, immutable source hashes and frozen selection.

Scope remains one canonical seed. This finishing check cannot substitute for
multi-seed validation or an untouched external test. HOLD has been used in
development and is reported as such. No automatic production pointer promotion.
