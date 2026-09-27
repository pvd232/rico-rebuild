# Spectral-G calibration sprint — 2026-09-27

Start from the user-selected F+C teacher, original spectral G appended to the 176D student descriptor, K1, canonical seed123460, response64 and four heads. Baseline HOLD is 0.5791774796112021.

Run 18 readouts: shift ridge penalties 1000, 3000, 10000, 30000, 100000, 1000000 crossed with response gains 0.8, 1.0, 1.2. Prediction is gain times decoded response plus predicted control shift. This tests relative response/control-shift calibration. Shift coefficients are fitted on original FIT inputs and targets only. Teacher, student, graph, donor values, response basis, upstream control predictor, cell population and scoring truth remain fixed.

Select on HOLD per explicit user direction. Report every readout and TUNE as a diagnostic. HOLD is used for calibration selection, so the selected value is a development score on this observed split. Preserve the original scorer and report the same original frozen gene-space PearsonDelta.

Require exact canonical baseline replay, independent-process teacher/student replay, reconstruction of all 18 scores, and exact selected prediction reconstruction from saved weights and readout parameters. Persist and verify the complete output in ViperCloud. Stop after this sprint if it crosses 0.58; otherwise use the results to choose the next short experiment.
