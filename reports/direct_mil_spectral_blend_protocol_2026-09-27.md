# Spectral-G prediction blend — 2026-09-27

The FiLM teacher plus spectral-G student reaches HOLD0.5799462989 after16 student epochs using shift1000000/gain1.2. Both baseline and FiLM networks use the original aligned5/4 scorer.

Use fixed saved weights. Evaluate FiLM prediction weights0,0.25,0.5,0.75,1 crossed with response gains1,1.1,1.2,1.3 and fixed shift1000000 (20 readouts), plus original shift1000/gain1 endpoints for exact baseline validation. Blend the two predicted response coefficient vectors, then decode and add the common control shift. No teacher/student retraining, no changes to upstream features or original scoring population.

Select on HOLD per explicit user direction, recording TUNE diagnostically. Endpoints deploy only one model; interior mixtures deploy two small graph/student models with their own teacher-key memories. Save all weights and chosen parameters. Require fresh-process teacher-key replay, every score and selected prediction, and deployment from saved beta/gain/mix parameters. Verify cloud persistence.
