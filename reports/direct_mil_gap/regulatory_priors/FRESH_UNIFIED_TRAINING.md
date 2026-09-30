# Fresh unified training: fixed experiment

This comparison freshly initializes every predictor parameter and trains for 16 complete FIT epochs (1,703 identities, batch128, 14 backbone updates per epoch). A single zero-update initialization created within this run is shared between arms for exact pairing. No historical trained predictor or cached prediction initializes or substitutes for the model. Epoch resumes load only this run's own newly trained states.

Arms: the eight-relation heterogeneous baseline with its fixed basis-sum readout; real bounded AG context plus directed activity and the signed common decoder; the same unified model with terminal activity targets permuted. The null preserves per-query coverage and channel scale. AG context remains common to real and shuffled, isolating the directed terminal assignment.

All arms optimize the common deployed-readout gene objective alongside the established coefficient, teacher-alignment, reconstruction and metric terms. The historical 0.618853 reference used a different training readout. This fresh baseline is a matched architecture control under the shared objective; it is not asserted to replay that historical endpoint exactly.

Backbone and other parameters use the original .001/.0003 eight-epoch stages. Shared activity gains receive one fresh Adam step per epoch (.05/.015) on the example-weighted average of all FIT minibatch gradients; all other trainable components update jointly each minibatch. This carries forward the population-gradient diagnostic without inherited gain moments. Context and activity bounds remain fixed from the integration work.

The run reports TUNE and HOLD every epoch, plus activity-off scores, influence, gradients, gains and losses. The endpoint is fixed at epoch16. No stopping or checkpoint choice uses HOLD/TUNE outcomes. HOLD remains a development set. A substantive positive result requires benefit over the freshly trained baseline, shuffled targets, and checkpoint-disabling controls; tiny differences alone are insufficient. One seed cannot establish reproducibility.

The teacher keys, Family64, donor memory, response basis and control inputs are reused FIT-derived inputs with recorded provenance and builder entry points. The predictor is trained freshly from those inputs; a complete upstream rebuild is a separate outstanding acceptance item. No external response-derived supervision is added.

GitHub Actions runs one complete epoch per job, saves checkpoints after every arm, validates strict reload, and retains epoch1/4/8/12/16 checkpoint artifacts. Numerical or coverage assertions stop the pipeline on failure.
