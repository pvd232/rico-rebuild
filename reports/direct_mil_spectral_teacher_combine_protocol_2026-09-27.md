# Teacher and spectral-G combinations — 2026-09-27

Combine the saved canonical seed123460 F+C FiLM and mean-pooling teacher variants with the original spectral-G 240D student. These teachers were previously evaluated only with the 176D student. Their weights and teacher keys are reused by exact hash from run36295392891.

Train a graph/student pair for each teacher with matched original initialization, original FIT-only loss and aligned 5/4 scorer, learning rate0.001, weight decay0.0001, batch128 and clip5. Evaluate student epochs8,12,16 under the original shift1000/gain1 and previous calibrated shift1000000/gain1.2 readouts. Include the original spectral-G baseline: 14 final scores.

Keep upstream features, graph topology, cell/response population, memory values, control predictor and scoring truth fixed. Select on HOLD per user direction; TUNE is diagnostic only. Require independent replay of all three teachers, all seven student checkpoints, all14 scores and selected predictions, then verify cloud persistence.
