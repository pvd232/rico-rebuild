# Calibrated decoder: fixed two-epoch learning probe

**The decoder correction remains stable through 28 updates. The mechanism still hurts prediction, while its influence falls sharply.** All three arms completed in 314.39 seconds under the predeclared 360-second compute cap.

[GitHub Actions](https://github.com/pvd232/rico-rebuild/actions/runs/36749145427) · [model hashes and artifact receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/calibrated_decoder_probe_v1/github_receipt.json) · [raw training record](../../../../../archive/reports/direct_mil_gap/regulatory_priors/calibrated_decoder_probe_v1/training_probe.json) · [comparison](../../../../../archive/reports/direct_mil_gap/regulatory_priors/calibrated_decoder_probe_v1/comparison.json)

## Fixed comparison

Each arm trains on all 1,703 FIT perturbations twice: two epochs, 14 updates per epoch, batch size 128 with the final partial batch retained. The run starts from the same reviewed AG parent and initialized decoder as the earlier experiments. Initial parameters and FIT/donor-hiding streams match across arms. The whole backbone, activity graph and shared decoder optimize jointly; inherited linear response gains remain fixed at 1. Family64 noise, teacher alignment, learning rates, losses, graph assets and split rules are unchanged.

This is a fresh matched two-epoch continuation from the common parent, not a resume of the three-update smoke checkpoints. The endpoint was fixed before training; TUNE and HOLD did not select an epoch or stop the run.

| Model or checkpoint intervention | TUNE | HOLD |
|---|---:|---:|
| Mechanism disabled during training | 0.661516 | 0.618089 |
| Real mechanism | 0.660475 | 0.617112 |
| Coverage/scale-matched shuffled targets | 0.660271 | 0.617018 |
| Real checkpoint, mechanism disabled at evaluation | 0.661666 | 0.618171 |

Real evidence exceeds shuffled evidence by only 0.000204 TUNE / 0.000094 HOLD. It trails the disabled-input training control by 0.001041 TUNE / 0.000976 HOLD. At the real checkpoint, disabling the mechanism improves TUNE by 0.001191 and HOLD by 0.001059. This endpoint provides no demonstrated biological gain.

The historical heterogeneous reference remains 0.662508 TUNE / 0.618853 HOLD; it was not retrained in this probe.

![Two-epoch scores and mechanism influence](../../../../../archive/reports/direct_mil_gap/regulatory_priors/calibrated_decoder_probe_v1/training_curves.png)

## What training actually did

The real mechanism starts with a deliberately substantial, untrained influence: 50% of fixed FIT calibration response RMS. That falls to **6.39% after epoch 1** and **5.22% after epoch 2**. The shuffled mechanism follows nearly the same trajectory, ending at 5.53%.

The real arm recovers from its disturbed initialization, reaching 0.617174 HOLD after epoch 1. Its second epoch ends slightly lower at 0.617112, with a smaller mechanism contribution. Correct and shuffled evidence have closely tracking curves. Recovery coincides with suppression of the added input; it does not establish that useful target-specific effects have been learned.

This is not a disconnected-gradient failure. The expression loss reaches process-source, relation and terminal parameters in both epochs; the real activity parameter update norm is 0.9413. The backbone and decoder also change. Numerical functioning and parameter movement are confirmed, while predictive utility remains absent at the measured endpoint.

## Does the nonlinear decoder recreate the earlier damage?

At the endpoint we also replace the new decoder with the inherited response-factor sum, keeping the trained AG backbone fixed. Comparing this to mechanism-disabled evaluation isolates the new nonlinear readout's contribution.

| Endpoint | TUNE | HOLD |
|---|---:|---:|
| Disabled-input control, full constrained decoder | 0.661516 | 0.618089 |
| Same control backbone, inherited decoder | 0.661498 | 0.618092 |
| Real backbone, full decoder with mechanism disabled | 0.661666 | 0.618171 |
| Same real backbone, inherited decoder | 0.661624 | 0.618162 |

The nonlinear readout changes HOLD by -0.0000037 in the control and +0.0000094 in the real arm without mechanism. The large earlier decoder harm has not reappeared through this route. The control's modest decline from its initial 0.618682 HOLD is also present with the inherited decoder, locating that remaining drift in the updated backbone.

For comparison, the earlier free decoder after two full epochs scored 0.611505 HOLD in the control, 0.609065 for real evidence and 0.609242 for shuffled evidence. The constrained versions score 0.618089, 0.617112 and 0.617018. Those archived comparisons share the initialized parameter hash; the new probe additionally verifies matching training streams across its three arms.

## Execution and limits

All 210 inherited response gains remain within 8e-8 of 1 at the recorded epoch boundaries. Maximum gradient norm is 0.426468, with zero clipped or nonfinite steps. Peak CUDA allocation is 12.59 GB. Input spectral norms finish at 1.494–1.497 against the 1.5 bound, and output norms remain at or below 1.016. The correction is feasible and stable for these 28 updates; the input maps are already close to their bound.

Each saved checkpoint strictly reloads and replays all reported split scores within 3e-7. The workflow independently recomputes the checkpoint hashes. [The original Actions artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36749145427/artifacts/11114381582) contains saved models, per-perturbation score arrays and logs. Aggregate JSON was recovered from the completed job's emitted result without changing numerical values. The full model archive was not independently downloaded and hashed on the workstation.

The retained AG regulatory graph and downstream process, signaling, stress and RNA routes are unchanged. This probe adds no external response supervision. It is single-seed development evidence; HOLD has been repeatedly inspected. It tests two epochs, not convergence or long-run stability. No additional full run was launched.

## Next question

The calibration correction is a functioning candidate, but the combined mechanism remains a prediction liability. A useful next diagnostic is to separate the activity channels at this saved checkpoint: identify whether particular routes carry helpful information, systematically wrong target directions, or effects that become harmful only when combined. That can use cached checkpoint predictions before committing to another training run.

[Runner at executed revision](https://github.com/pvd232/rico-rebuild/blob/f9601d9ec124d9add5ca7e5796e79df5de31e3ca/tools/check_shared_mechanism_decoder.py) · [calibrated decoder](../../../../src/rico/domain/shared_mechanism_decoder.py) · [plot/comparison reproduction](../../../../../tools/report_calibrated_decoder_probe.py)
