# Spectral-G aligned scorer sprint — 2026-09-27

Continuation at three learning rates lowered training loss but did not beat the 0.5798165064 calibrated baseline. Stop that direction.

Probe q weights 4,5,6 crossed with Family64 weights 3,4,5 using the existing epoch16 queries. Select three distinct nonbaseline scorer pairs by HOLD. Probe-only predictions cannot become the go-forward model.

For each selected pair, train graph and student jointly from the original matched initialization for 16 epochs with the same scorer in training and inference. Keep the original FIT-only loss, teacher keys, response/input representations, donor memory and cell/scoring population. Evaluate epochs8,12,16 using the two already-fixed readouts (shift1000/gain1 and shift1000000/gain1.2). This is 20 final rows including the two original baseline readouts. Select on HOLD per user direction; TUNE is diagnostic only.

Save all weights and selected parameters. Require exact original baseline recovery, independent-process replay of every final score and selected prediction, and verified ViperCloud persistence. Report the exploratory probe and matched retraining separately.
