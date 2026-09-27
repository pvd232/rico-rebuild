# Response mean/deviation calibration — 2026-09-27

Separate the effect of the FIT-average response from the perturbation-specific deviation. Define mean_response = mean(FIT response coefficients) @ frozen decoder.T. Prediction is a * decoded_response + (b-a) * mean_response + predicted control shift, equivalent to a * (decoded_response-mean_response) + b * mean_response + shift.

Test a in 1,1.2,1.4 and b in 0.8,1,1.2,1.4 at the original shift penalty1000 and previous calibrated penalty1000000 (24 readouts). Keep all neural weights, original aligned 5/4 scorer, graph and upstream representations fixed. Both the average response and ridge shifts are fitted using FIT only. No perturbation-specific labels enter inference.

The panel includes exact original and calibrated baselines. Select on HOLD per explicit user direction, recording TUNE as a diagnostic. Require fresh-process teacher/student replay, FIT-mean reconstruction, every score, and deployment from the saved beta/gains/mean. Persist all selected parameters and predictions with verified cloud hashes.
